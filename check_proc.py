import psutil, os, time, signal

target_pid = 12516
print(f"Attempting to kill PID {target_pid}...")

try:
    p = psutil.Process(target_pid)
    print(f"Process found: {p.name()}")
    print(f"Status: {p.status()}")
    print(f"Cmdline: {p.cmdline()}")

    # Try terminate first
    p.terminate()
    print("Sent SIGTERM...")
    time.sleep(2)

    if p.is_running():
        print("Still running, sending SIGKILL...")
        p.kill()
        time.sleep(1)

    if p.is_running():
        print("WARNING: Process still running!")
    else:
        print("Process terminated.")

except psutil.NoSuchProcess:
    print("Process already dead.")
except psutil.AccessDenied:
    print("Access denied. Try running as administrator.")
except Exception as e:
    print(f"Error: {e}")

# Check remaining
print("\n=== Remaining Python processes ===")
for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
    if 'python' in proc.name().lower():
        try:
            cmdline = ' '.join(proc.cmdline()) if proc.cmdline() else ''
            print(f"PID {proc.pid}: {cmdline[:80]}")
        except:
            print(f"PID {proc.pid}: {proc.name()}")
