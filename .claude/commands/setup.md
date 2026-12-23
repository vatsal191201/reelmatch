---
description: Install everything ReelMatch needs and prove it works
---
Set up this computer. It is safe to run again at any time.

1. Tell the user it takes about ten to fifteen minutes the first time and that you will do it all.
2. macOS or Linux: run `./setup.sh`. Windows: run `powershell -ExecutionPolicy Bypass -File setup.ps1`.
   Give it a long timeout (10 minutes) or run it in the background; the downloads are large.
3. If it prints `SETUP STOPPED`, explain that line in plain words. When it needs a password or an app store, only the user can do that step:
   give them the exact line to paste, wait, then run setup again.
4. It worked only if the last output has `"ok": true` with a `self_test` and a list of `models`. Otherwise read the error and fix the cause.
5. Finish with: it works, and they can now type `/match` with a reel and a folder of clips.
