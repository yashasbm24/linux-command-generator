"""Run an explicitly approved command. This is not a security sandbox."""
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time

LIMIT = 65536

def clean_env():
    # Do not forward API keys or other app variables to Bash.
    allowed = ('HOME', 'USER', 'LOGNAME', 'PATH', 'LANG', 'LC_ALL', 'TERM',
               'DISPLAY', 'WAYLAND_DISPLAY', 'XDG_RUNTIME_DIR', 'DBUS_SESSION_BUS_ADDRESS',
               'XAUTHORITY')
    return {k: v for k, v in os.environ.items() if k in allowed}

def directory(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError('Working directory must be an absolute path or start with ~.')
    path = path.resolve()
    if not path.is_dir():
        raise ValueError('The selected working directory does not exist.')
    return str(path)

# Ubuntu 25.10+ ships Ptyxis instead of GNOME Terminal, so check it first.
TERMINALS = (('ptyxis', ['--standalone', '--']), ('gnome-terminal', ['--']),
             ('xterm', ['-e']), ('x-terminal-emulator', ['-e']))

def find_terminal():
    for name, flags in TERMINALS:
        path = shutil.which(name)
        if path:
            return [path, *flags]
    return None

def terminal_problem():
    """Return why desktop mode cannot run here, or None when it can."""
    if not (os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')):
        return ('Neither DISPLAY nor WAYLAND_DISPLAY is set for this app. '
                'Start Streamlit from a terminal inside your desktop session, not over SSH or a service.')
    if not find_terminal():
        return 'No supported terminal found (ptyxis, gnome-terminal, xterm or x-terminal-emulator).'
    return None

def terminal_available():
    return terminal_problem() is None

def run_command(command, cwd, timeout=30, echo=False):
    if sys.platform != 'linux':
        raise ValueError('Execution requires Linux.')
    cwd = directory(cwd)
    if not command.strip() or len(command) > 12000 or '\x00' in command:
        raise ValueError('Command is empty or too long.')
    bash = shutil.which('bash')
    if not bash:
        raise ValueError('Bash was not found.')
    check = subprocess.run([bash, '--noprofile', '--norc', '-n'], input=command,
                           text=True, capture_output=True, env=clean_env(), timeout=5)
    if check.returncode:
        return {'exit_code': check.returncode, 'output': check.stderr,
                'status': 'Syntax error; command was not executed', 'truncated': False}
    # errexit: a multi-step script stops at the first failing step instead of
    # running later steps and reporting the last step's exit code.
    process = subprocess.Popen([bash, '--noprofile', '--norc', '-o', 'errexit', '-c', command],
        cwd=cwd, env=clean_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, start_new_session=True)
    output = bytearray()
    timed_out = False
    truncated = False
    started = time.monotonic()
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    try:
        while selector.get_map():
            if time.monotonic() - started >= timeout:
                timed_out = True
                break
            for key, _ in selector.select(.1):
                chunk = os.read(key.fileobj.fileno(), 4096)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                remaining = LIMIT - len(output)
                output.extend(chunk[:remaining])
                if echo and remaining:
                    print(chunk[:remaining].decode('utf-8', errors='replace'), end='', flush=True)
                if len(chunk) > remaining:
                    truncated = True
        # Also covers a process which closed stdout but continues running.
        if not timed_out:
            try:
                process.wait(timeout=max(.01, timeout-(time.monotonic()-started)))
            except subprocess.TimeoutExpired:
                timed_out = True
    finally:
        # Terminate this command's process group, including ordinary background children.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        selector.close()
        process.stdout.close()
    return {'exit_code': process.returncode, 'output': output.decode('utf-8', errors='replace'),
            'status': 'Timed out' if timed_out else 'Finished', 'truncated': truncated}

def execute(command, cwd, timeout=30, desktop=True):
    cwd = directory(cwd)
    if not desktop:
        return run_command(command, cwd, timeout)
    problem = terminal_problem()
    if problem:
        raise ValueError(problem + ' Or select "Bash with output in this app".')
    with tempfile.TemporaryDirectory(prefix='copilot-') as tmp:
        job = Path(tmp) / 'job.json'
        result = Path(tmp) / 'result.json'
        job.write_text(json.dumps({'command':command, 'cwd':cwd, 'timeout':timeout}))
        args = [sys.executable, '-I', str(Path(__file__).resolve()), str(job), str(result)]
        subprocess.Popen([*find_terminal(), *args], env=clean_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + timeout + 15
        while time.monotonic() < deadline:
            if result.exists():
                return json.loads(result.read_text())
            time.sleep(.1)
        raise RuntimeError('No result received from the terminal. Check the terminal before retrying; execution status is unknown.')

def dispatch_tool(tool_name, arguments, timeout=30, desktop=False):
    """Dispatch one APPROVED LLM function_call to the existing Bash executor.

    Never invoke this before the Streamlit approval button is clicked.
    The model selects the name/arguments, but the app controls authorization.
    """
    if tool_name != 'execute_linux_command':
        raise ValueError('Unsupported tool: '+str(tool_name))
    if not isinstance(arguments, dict) or set(arguments) != {'command', 'working_directory'}:
        raise ValueError('Invalid execute_linux_command arguments.')
    if not isinstance(arguments['command'], str) or not isinstance(arguments['working_directory'], str):
        raise ValueError('Tool arguments must be strings.')
    return execute(arguments['command'], arguments['working_directory'], timeout, desktop)

if __name__ == '__main__':
    job_path, result_path = map(Path, sys.argv[1:3])
    job = json.loads(job_path.read_text())
    print('Linux Command Copilot — approved command\n')
    print('Directory:', job['cwd'])
    print('$', job['command'], '\n', flush=True)
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Terminal closed')
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupted)
    try:
        result = run_command(job['command'], job['cwd'], job['timeout'], echo=True)
    except (Exception, KeyboardInterrupt) as error:
        result = {'status':'Execution error', 'output':str(error), 'exit_code':None, 'truncated':False}
    temporary = result_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result))
    temporary.replace(result_path)
    print('\n', result['status'], '| Exit code:', result['exit_code'])
    try:
        input('\nPress Enter to close this terminal…')
    except EOFError:
        pass
