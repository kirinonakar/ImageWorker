use std::io;
use std::os::windows::io::{FromRawHandle, OwnedHandle};
#[cfg(test)]
use std::process::Command;
use windows_sys::Win32::System::{JobObjects::*, Threading::GetCurrentProcess};

pub fn install() -> io::Result<()> {
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    limits.BasicLimitInformation.LimitFlags =
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
    // An unnamed, non-inheritable handle keeps ownership local to this process.
    unsafe {
        let raw = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if raw.is_null() {
            return Err(io::Error::last_os_error());
        }
        let job = OwnedHandle::from_raw_handle(raw);
        if SetInformationJobObject(
            raw,
            JobObjectExtendedLimitInformation,
            std::ptr::from_ref(&limits).cast(),
            size_of_val(&limits) as u32,
        ) == 0
            || AssignProcessToJobObject(raw, GetCurrentProcess()) == 0
        {
            return Err(io::Error::last_os_error());
        }
        // The owner itself belongs to the job. Let Windows close its last handle
        // at process exit, after application cleanup.
        std::mem::forget(job);
    }
    Ok(())
}

#[test]
fn gui_exit_stops_running_worker() -> io::Result<()> {
    use std::io::{BufRead, Read};
    use std::process::Stdio;
    use windows_sys::Win32::{
        Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT},
        System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject},
    };

    const ROLE: &str = "IW_GUI_JOB_TEST_ROLE";
    let mut command = Command::new(std::env::current_exe()?);
    command.args([
        "--exact",
        "process_job::gui_exit_stops_running_worker",
        "--nocapture",
    ]);
    match std::env::var(ROLE).as_deref() {
        Ok("worker") => std::thread::sleep(std::time::Duration::from_secs(20)),
        Ok("gui") => {
            install()?;
            let worker = command
                .env(ROLE, "worker")
                .stdout(Stdio::null())
                .stdin(Stdio::null())
                .spawn()?;
            println!("\nworker={}", worker.id());
            // Wait for the test harness to acquire a handle before exiting.
            std::io::stdin().read_exact(&mut [0])?;
        }
        _ => {
            let mut gui = command
                .env(ROLE, "gui")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?;
            let mut output = io::BufReader::new(gui.stdout.take().unwrap());
            let pid = (&mut output)
                .lines()
                .find_map(|line| line.ok()?.strip_prefix("worker=")?.parse().ok())
                .expect("GUI did not start a worker");
            unsafe {
                let raw = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
                if raw.is_null() {
                    return Err(io::Error::last_os_error());
                }
                let _worker = OwnedHandle::from_raw_handle(raw);
                assert_eq!(WaitForSingleObject(raw, 0), WAIT_TIMEOUT);
                io::Write::write_all(gui.stdin.as_mut().unwrap(), &[1])?;
                assert!(gui.wait()?.success());
                assert_eq!(WaitForSingleObject(raw, 3000), WAIT_OBJECT_0);
            }
        }
    }
    Ok(())
}
