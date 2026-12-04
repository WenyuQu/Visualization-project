ULM_App1.1 (portable, Windows 10/11 x64)

1. Extract the entire ZIP to a short, writable folder outside Program Files, such as E:\Apps.
   If your Windows extraction tool has a 260-character path limit, keep the folder path you select to 65 characters or fewer.
2. Double-click "ULM App.exe".
   (No exe? Double-click START_ULM_APP.cmd.)

To reopen older runs, use Change workspace and select the existing workspace folder.
Runs are saved in the "workspace" folder beside the exe.
"Reconstruct and render": Wenyu's vessels + measured bubbles.
"Render only": measured bubbles without the reconstruction.
Large reconstructions can still take hours. Use Render only unless you need a vessel surface.

For each MAT file, the app prepares vessel tracks and measured bubbles separately while the file is still in the operating system's read cache. Render only skips vessel work. Up to eight readers can run at once, depending on input size, available memory and CPU capacity. Jerman filtering shares the CPU across overlapping slices and uses one global maximum per scale. No CUDA installation is needed.

Keep a completed run in the same workspace to speed up repeat selections. The app checks input contents and calibration. It can reuse individual acquisitions when only part of the selection changes. An exact repeat can also reuse verified vessel outputs and playback arrays. The app still checks the inputs and prepares visibility. Older runs without verification records may need one fresh pass. The extra per-file caches use local disk space. Delete in Previous runs clears the selected run's caches.

In Previous runs, select a run and click Delete to clear its caches. Original MAT files, exports and final vessel reconstruction results are kept.
Export film defaults to 0.05× bubble playback, so one second of video shows 50 ms of bubble motion.
You can change Bubble playback speed for each export. The MP4 frame rate defaults to 30 fps.

If the app closes with an error, see workspace\ulm-app.log.
