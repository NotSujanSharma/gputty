# gputty

[![PyPI](https://img.shields.io/pypi/v/gputty)](https://pypi.org/project/gputty/)
[![CI](https://github.com/NotSujanSharma/gputty/actions/workflows/ci.yml/badge.svg)](https://github.com/NotSujanSharma/gputty/actions/workflows/ci.yml)

**A real terminal on Google Colab and Kaggle GPUs, from your own terminal.** Plus Kaggle GPUs as a
remote Jupyter server for JupyterLab or VS Code.

No VS Code. No browser tab. No ngrok or SSH tunnels. One command and you're in a shell on a
T4 / L4 / A100 / TPU machine, ready to `pip install`, `git clone` and train.

```console
$ gputty kaggle --gpu
Starting a NvidiaTeslaT4 session on you/gputty…
Connected to Kaggle session 380591095 (NvidiaTeslaT4)  (Enter ~. to detach)
/kaggle/working# nvidia-smi --query-gpu=name,memory.total --format=csv
name, memory.total [MiB]
Tesla T4, 15360 MiB
Tesla T4, 15360 MiB
```

| Backend          | Hardware                                     |
| ---------------- | -------------------------------------------- |
| `gputty colab`   | CPU, GPU (T4, L4, A100… per your plan), TPU  |
| `gputty kaggle`  | CPU, 2× T4 GPU, TPU v5e-8                    |

On both, your shell runs in tmux on the remote machine, so it survives detaching and dropped
connections: run `gputty colab` / `gputty kaggle` again and you're back in the same shell, with
its output.

## Install

```sh
uv tool install gputty      # with uv (recommended)
pipx install gputty         # or with pipx
uvx gputty --help           # or try it without installing
```

Requires Python 3.10+ on Linux, macOS or Windows. Upgrade with `uv tool upgrade gputty` (or
`pipx upgrade gputty`). To run the latest unreleased code, install from Git instead:
`uv tool install git+https://github.com/NotSujanSharma/gputty`.

### Windows

Use PowerShell in Windows Terminal with interactive input and output. For the Kaggle CLI's
OAuth login, install gputty with Python 3.11 or later. WSL is optional.
The Windows client uses the console's virtual terminal support and sends size changes
to the remote shell. The remote Linux environment still provides Bash and tmux.

```powershell
uvx --from kaggle kaggle auth login
gputty kaggle                 # start with a CPU session
# After detaching with Enter then ~.
gputty kaggle ls
gputty kaggle rm (Read-Host "Session ID to stop")
```

Use the installed `gputty` command for all operations. Running `python -m gputty`
can select a separate environment without the SDK. From a source checkout,
`.\src\kaggle-win.cmd --gpu` runs the GPU command through uv.

## Google Colab

```sh
gputty colab login           # once: sign in with Google in your browser
gputty colab                 # CPU runtime (reuses one you already have)
gputty colab --gpu           # T4 GPU; or --gpu L4, --gpu A100, … (see `specs`)
gputty colab --tpu           # TPU runtime
gputty colab --highmem       # high-RAM shape (combine with the above)
gputty colab specs           # runtime types your account is eligible for
gputty colab ls              # assigned runtimes
gputty colab rm              # release the runtime (or: rm <id> / rm --all)
```

## Kaggle

The client checks `KAGGLE_API_TOKEN`, then `~/.kaggle/access_token`, then the official
SDK for `~/.kaggle/credentials.json`. Windows installs the SDK with Python 3.11+.
On Linux or macOS, add `--with "kagglesdk>=0.1.40"` to the uv install command for
CLI OAuth. On Python 3.10, use the environment variable or the access token file.

```sh
kaggle auth login            # once, via the official Kaggle CLI (or set KAGGLE_API_TOKEN)
gputty kaggle                # CPU session (reuses a running one)
gputty kaggle --gpu          # 2× T4 GPU session
gputty kaggle --tpu          # TPU v5e-8 session
gputty kaggle server --gpu   # print the session's Jupyter server URL (see below)
gputty kaggle ls             # sessions started by gputty
gputty kaggle rm             # stop the session (or: rm <id> / rm --all)
```

Sessions run in a private, empty notebook named `<you>/gputty`, created on first use. Pass
`--notebook owner/slug` to use one of your own notebooks (and its attached datasets) instead.

### Kaggle notebooks in your own editor

Kaggle has no VS Code extension, but every session runs a Jupyter server. `gputty kaggle server`
starts (or reuses) a session and prints its URL, so any client that can connect to a remote
Jupyter server can run notebooks on Kaggle's GPUs:

```sh
gputty kaggle server --gpu
```

- **JupyterLab:** run the `jupyter lab --gateway-url=… --GatewayClient.ws_url=…` command it
  prints. JupyterLab runs locally, with your local files, and kernels run on Kaggle.
- **VS Code:** *Select Kernel → Existing Jupyter Server*, then paste the URL.

`gputty kaggle` shells and editor kernels can share one session. The URL embeds an access token, so
treat it like a password. Files written to `/kaggle/working` stay on the session and aren't saved
back to the notebook.

## Detaching and quotas

Press **Enter, then `~.`** to detach, like ssh. Your shell keeps running in tmux, and so does
anything you started in it: a training run carries on while you're away, and if your connection
drops, the next `gputty colab` / `gputty kaggle` reattaches to it. Typing `exit` ends the shell;
the next attach starts a fresh one.

Detaching **leaves the runtime/session running and consuming quota** until you `rm` it or the
provider's idle or run-time limit ends it. gputty tells you which happened when you get
disconnected. When a session ends, its files go with it, so save checkpoints somewhere persistent
(Hugging Face Hub, a Kaggle dataset, GCS) during long runs.

`-h` / `--help` works on every command.

## How it works

**Colab** uses the same public API as Google's official
[Colab VS Code extension](https://github.com/googlecolab/colab-vscode):

1. Google OAuth (loopback redirect + PKCE) using the extension's OAuth client. Its config is
   read from the published extension package on first run, not stored in this repo.
2. `colaboratory.googleapis.com/v1beta/runtimes` to assign or list runtimes.
3. A websocket to the runtime's `/colab/tty` endpoint, authenticated with the runtime proxy token.

**Kaggle** uses the API that ships with Kaggle's own SDK:

1. `CreateKernelSession` starts an interactive session and returns its Jupyter server URL.
2. Kaggle's proxy blocks Jupyter's terminal websocket, so gputty opens the kernel's websocket
   instead and runs a few lines of Python in the kernel that fork a tmux client on a PTY.
3. Terminal I/O and resizes are relayed over Jupyter comm messages.
4. `server` just hands you the session's Jupyter URL. Kernels and their websockets work through
   the proxy; only the terminal websocket is blocked.

gputty saves Colab credentials and session URLs under `~/.config/gputty/` by default.
On POSIX, new files use mode 600. On Windows, files inherit directory permissions.
Keep this directory private. Kaggle manages its own login under `~/.kaggle/`.

## Development

```sh
git clone https://github.com/NotSujanSharma/gputty && cd gputty
uv run gputty --help          # run from source
uv run python -m unittest discover -s tests -v
uv build                      # build sdist + wheel into dist/
```

CI builds and installs the wheel on Linux, macOS and Windows with Python 3.10, 3.12
and 3.14. Tests use loopback WebSockets and simulated cloud endpoints. They require
no account or GPU quota. For a live check, try arrow keys, Ctrl+C, a window resize,
and detach and reconnect before stopping the test session.

For releases, bump `__version__` in `src/gputty/__init__.py`, commit, then push a matching `vX.Y.Z`
tag. The release workflow requires the CI matrix to pass, verifies the tag and creates
a GitHub release. PyPI publishing also requires trusted publishing and the repository
variable `PUBLISH_TO_PYPI` set to `true`.

## Disclaimer

Unofficial and not affiliated with Google or Kaggle. The Colab backend reuses the official Colab
extension's API and OAuth client, and the Kaggle backend uses an undocumented Kaggle API call, so
either may break if those change. Use within the
[Colab](https://research.google.com/colaboratory/faq.html) and
[Kaggle](https://www.kaggle.com/terms) terms of service.

## License

[MIT](LICENSE)
