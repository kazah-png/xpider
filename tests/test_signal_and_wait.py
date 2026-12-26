"""One signal per cooperative SignalObjectAndWait, including retries."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.sync import (
    Blocked, EventTable, INFINITE, WAIT_ABANDONED_0, WAIT_FAILED, WAIT_TIMEOUT,
    event_services, sync_service_placeholders,
)
from xpider_emu.threads import Scheduler, THREAD_HANDLE_BASE, TICKS_PER_MILLISECOND

HIGH=0xbadabeef00000000


class SignalWaitTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        self.mem.map(0x1000,128,"rw")
        self.cpu=CPU(self.mem,rip=0x1000)
        self.scheduler=Scheduler(self.mem,self.cpu)
        self.table=EventTable(self.scheduler)
        self.errors=[123]
        self.services=event_services(self.table,self.mem,set_last_error=self.errors.append)
        self.call=self.services["kernel32.dll","SignalObjectAndWait"]

    def test_seeded_poll_ledger_events_mutex_semaphore_aliases(self):
        rng=random.Random(0x51a1)
        table=self.table
        handles=[table.create(False,False),table.create(True,False),
                 table.create_mutex(True),table.create_semaphore(1,3)]
        objects=[["event",False,False],["event",True,False],
                 ["mutex",1],["semaphore",1,3]]
        by_id={h:i for i,h in enumerate(handles)}
        for h in handles:
            alias,error=table.duplicate(h)
            self.assertEqual(error,0)
            by_id[alias]=by_id[h]
        live=tuple(by_id)
        for _ in range(2048):
            src=rng.choice(live+(0,live[0]+(1<<32)))
            dst=rng.choice(live+(0,live[0]+(1<<32)))
            error=0
            result=WAIT_FAILED
            if src not in by_id or dst not in by_id:
                error=6
            else:
                signal=objects[by_id[src]]
                target=objects[by_id[dst]]
                if signal[0]=="event":
                    signal[2]=True
                elif signal[0]=="mutex":
                    if not signal[1]:error=288
                    else:signal[1]-=1
                elif signal[1]==signal[2]:
                    error=298
                else:
                    signal[1]+=1
                if not error:
                    result=0
                    if target[0]=="event":
                        if not target[2]:result=WAIT_TIMEOUT
                        elif not target[1]:target[2]=False
                    elif target[0]=="mutex":
                        target[1]+=1
                    elif target[1]:
                        target[1]-=1
                    else:
                        result=WAIT_TIMEOUT
            before=len(self.errors)
            self.assertEqual(self.call(src,dst,HIGH,HIGH),result)
            self.assertEqual(self.errors[before:],[error] if error else [])
            for h,i in by_id.items():
                model=objects[i]
                obj=table.get(h)
                if model[0]=="event":self.assertEqual(obj.signaled,model[2])
                elif model[0]=="mutex":
                    self.assertEqual((obj.owner,obj.recursion),(0 if model[1] else None,model[1]))
                else:self.assertEqual(obj.count,model[1])
            self.assertFalse(table._signal_waits)

    def test_no_repeat_on_spurious_wake_or_consumed_target(self):
        table=self.table
        sem=table.create_semaphore(0,4)
        event=table.create()
        self.scheduler.create_thread(0x1000)
        start=self.cpu.tsc
        deadline=start+10*TICKS_PER_MILLISECOND
        with self.assertRaises(Blocked):
            self.call(sem,event,HIGH|10,HIGH)
        self.assertEqual(self.scheduler.index,1)
        self.assertEqual(self.scheduler.threads[0].waiting_until,deadline)
        self.assertEqual(table.get(sem).count,1)
        self.assertEqual(table.wait(sem),0)
        # Another thread signals and consumes the auto-reset event before
        # the caller retries; retry must not post a second semaphore unit.
        table.set(event)
        self.assertEqual(table.wait(event),0)
        self.cpu.tsc=start+2*TICKS_PER_MILLISECOND
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index,0)
        with self.assertRaises(Blocked):
            self.call(sem,event,10,0)
        self.assertEqual(table.get(sem).count,0)
        self.assertEqual(self.scheduler.threads[0].waiting_until,deadline)
        self.assertEqual(self.scheduler.index,1)
        table.set(event)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.call(sem,event,10,0),0)
        self.assertEqual(table.get(sem).count,0)
        self.assertEqual(table.wait(event),WAIT_TIMEOUT)
        self.assertFalse(table._signal_waits)
        self.assertIsNone(self.scheduler.threads[0].waiting_until)
        self.assertEqual(self.errors,[123])

    def test_timeout_and_source_closed_after_initial_release(self):
        table=self.table
        source=table.create_semaphore(0,3)
        target=table.create()
        alias,_=table.duplicate(source)
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.call(source,target,3,0)
        self.assertEqual(table.get(alias).count,1)
        self.assertEqual(table.close(source),1)
        # Source is no longer needed; the original target retains its
        # deadline. Expiry doesn't undo the initial signal or post again.
        deadline=self.scheduler.threads[0].waiting_until
        self.cpu.tsc=deadline
        self.assertTrue(self.scheduler.wake_sleepers(deadline))
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.call(source,target,3,0),WAIT_TIMEOUT)
        self.assertEqual(table.get(alias).count,1)
        self.assertIsNone(self.scheduler.threads[0].waiting_until)
        self.assertFalse(table.get(target).waiters)
        self.assertFalse(table._signal_waits)
        self.assertEqual(self.errors,[123])

    def test_mutex_release_once_and_closed_target_retry(self):
        table=self.table
        mutex=table.create_mutex(True)
        target=table.create()
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.call(mutex,target,10,0)
        self.assertEqual(self.scheduler.index,1)
        self.assertEqual(table.wait(mutex,0),0)
        self.assertEqual(table.get(mutex).owner,1)
        table.set(target)
        self.scheduler.switch()
        self.assertEqual(self.call(mutex,target,10,0),0)
        self.assertEqual(table.get(mutex).owner,1)
        self.assertEqual(table.get(mutex).recursion,1)
        self.assertEqual(self.errors,[123])
        sem=table.create_semaphore(0,4)
        with self.assertRaises(Blocked):
            self.call(sem,target,10,0)
        self.assertEqual(table.close(target),0)
        table.set(target)
        # Waking removes the old registration. Closing the target before
        # retry is invalid guest usage, handled without posting again.
        self.assertEqual(table.close(target),1)
        self.scheduler.switch()
        self.assertEqual(self.call(sem,target,10,0),WAIT_FAILED)
        self.assertEqual(self.errors[-1],6)
        self.assertEqual(table.get(sem).count,1)
        self.assertFalse(table._signal_waits)
        self.assertIsNone(self.scheduler.threads[0].waiting_until)

    def test_invalid_args_and_release_errors_precede_any_signal(self):
        table=self.table
        event=table.create()
        mutex=table.create_mutex()
        full=table.create_semaphore(3,3)
        timer=table.create_timer()
        table.add_thread(THREAD_HANDLE_BASE)
        for src,dst,alert,error in (
            (event,0,0,6),(event,event+(1<<32),0,6),(event,full,1,87),
            (timer,event,0,6),(THREAD_HANDLE_BASE,event,0,6),(mutex,event,0,288),
            (full,event,0,298),(True,event,0,6),(event,False,0,6),
            (event,event,0xffffffff,87),
        ):
            self.assertEqual(self.call(src,dst,0,alert),WAIT_FAILED)
            self.assertEqual(self.errors[-1],error)
            self.assertFalse(table.get(event).signaled)
            self.assertEqual(table.get(full).count,3)
            self.assertIsNone(table.get(mutex).owner)
            self.assertFalse(table._signal_waits)
        self.assertEqual(table.signal_and_wait(event,event,-1),(WAIT_FAILED,87))
        self.assertEqual(table.signal_and_wait(event,event,INFINITE+1),(WAIT_FAILED,87))

    def test_timer_thread_and_abandoned_mutex_wait_targets(self):
        table=self.table
        event=table.create()
        timer=table.create_timer()
        table.set_timer(timer,-100)
        table.add_thread(THREAD_HANDLE_BASE)
        self.assertEqual(self.call(event,timer,0,0),WAIT_TIMEOUT)
        self.assertEqual(table.wait(event),0)
        self.cpu.tsc=10
        self.assertEqual(self.call(event,timer,0,0),0)
        self.assertEqual(table.wait(event),0)
        self.assertEqual(self.call(event,THREAD_HANDLE_BASE,0,0),WAIT_TIMEOUT)
        table.signal_thread(THREAD_HANDLE_BASE)
        self.assertEqual(self.call(event,THREAD_HANDLE_BASE,0,0),0)
        self.assertEqual(table.wait(event),0)
        mutex=table.create_mutex(True)
        self.scheduler.create_thread(0x1000)
        self.scheduler.switch()
        table.abandon_thread(0)
        self.assertEqual(self.call(event,mutex,0,0),WAIT_ABANDONED_0)
        self.assertEqual(table.get(mutex).owner,1)
        self.assertEqual(self.errors,[123])

    def test_retry_termination_and_argument_mismatch_cleanup(self):
        table=self.table
        sem=table.create_semaphore(0,4)
        event=table.create()
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.call(sem,event,10,0)
        self.assertEqual(self.scheduler.index,1)
        self.scheduler.wake(0)
        self.scheduler.switch()
        self.assertEqual(self.call(sem,event,11,0),WAIT_FAILED)
        self.assertEqual(self.errors[-1],87)
        self.assertEqual(table.get(sem).count,1)
        self.assertFalse(table.get(event).waiters)
        self.assertIsNone(self.scheduler.threads[0].waiting_until)
        self.assertFalse(table._signal_waits)
        # A later call by that thread is independent.
        self.assertEqual(self.call(sem,event,0,0),WAIT_TIMEOUT)
        self.assertEqual(table.get(sem).count,2)
        with self.assertRaises(Blocked):
            self.call(sem,event,INFINITE,0)
        self.assertEqual(table.get(sem).count,3)
        self.scheduler.wake(0)
        self.scheduler.switch()
        self.scheduler.exit_current(0)
        self.scheduler.switch()
        self.assertNotIn(0,table._signal_waits)
        self.assertNotIn(0,table.get(event).waiters)
        self.assertEqual(table.get(sem).count,3)


def guest():
    names=("CreateSemaphoreW","CreateEventW","CreateThread","WaitForSingleObject",
           "SignalObjectAndWait","SetEvent","GetLastError","SetLastError")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    result,params=0x3100,0x3180
    code=bytearray()
    base=0x1000
    def emit(hexstr):code.extend(bytes.fromhex(hexstr))
    def rel(prefix,target):
        emit(prefix);code.extend(struct.pack("<i",target-(base+len(code)+4)))
    def call(name):rel("ff 15",iat[name])
    def record(i):rel("89 05",result+4*i)
    emit("48 83 ec 38 31 c9 31 d2 41 b8 03 00 00 00 45 31 c9")
    call("CreateSemaphoreW");emit("48 89 c3");rel("48 89 05",params)
    emit("31 c9 31 d2 45 31 c0 45 31 c9")
    call("CreateEventW");emit("48 89 c6");rel("48 89 05",params+8)
    emit("31 c9 31 d2 49 b8 "+(IMAGE_BASE+0x1100).to_bytes(8,"little").hex())
    rel("4c 8d 0d",params)
    emit("48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("b9 7b 00 00 00");call("SetLastError")
    emit("48 89 d9 48 89 f2 41 b8 ff ff ff ff 49 b9 00 00 00 00 01 00 00 00")
    call("SignalObjectAndWait");record(0)
    call("GetLastError");record(1)
    emit("48 89 d9 31 d2");call("WaitForSingleObject");record(2)
    emit("48 89 d9 48 89 f2 45 31 c0 41 b9 01 00 00 00")
    call("SignalObjectAndWait");record(3);call("GetLastError");record(4)
    emit("48 89 d9 31 d2");call("WaitForSingleObject");record(5)
    emit("48 83 c4 38 31 c0 c3")
    assert len(code)<=0x100
    entry=bytes(code)
    code.clear();base=0x1100
    emit("48 83 ec 28 48 89 cf 48 8b 0f ba ff ff ff ff")
    call("WaitForSingleObject");record(6)
    emit("48 8b 0f 31 d2");call("WaitForSingleObject");record(7)
    emit("48 8b 4f 08");call("SetEvent");record(8)
    emit("48 83 c4 28 31 c0 c3")
    text=entry.ljust(0x100,b"\x90")+code
    data=build_image(code=text,callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x20*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        at=0x400+rva-0x2000
        raw=bytes(2)+name.encode("ascii")+bytes(1)
        data[at:at+len(raw)]=raw
    return data


class SignalWaitGuestTests(unittest.TestCase):
    def test_guest_handoff_and_errors_all_backends(self):
        image=parse_pe(guest())
        self.assertIn(("kernel32.dll","SignalObjectAndWait"),sync_service_placeholders())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True,win32_threads=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                              win32_sync=True,backend=backend)
            try:
                cpu.run(1000)
                self.assertEqual(struct.unpack("<9I",cpu.memory.read(IMAGE_BASE+0x3100,36)),
                                 (0,123,WAIT_TIMEOUT,WAIT_FAILED,87,WAIT_TIMEOUT,0,WAIT_TIMEOUT,1))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
