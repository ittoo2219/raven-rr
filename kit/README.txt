RAVEN RR 0.1.0 preview - GPU check
==================================

日本語
------
RAVEN RR（オープンな軽量 AI レイ再構成。レイトレースのノイズを取る処理）が、この PC の GPU で
手直しなしで正しく動くかを確かめるためのセットです。インストールは要りません。5〜10 分ほどかかります。

1. 開いている作業を保存し、ゲームなど重いアプリを閉じてください
   （初めての GPU で動かすので、万一 GPU が止まると画面が数秒固まり、Windows が自動で戻すことがあります）
2. この zip を展開したフォルダで run_check.bat をダブルクリックします
   - 署名のない exe なので「Windows によって PC が保護されました」と出たら、「詳細情報」→「実行」を押してください
3. 黒い画面で順に進みます（機能の問い合わせ → D3D12 で 1 フレーム → 64 フレーム → 時間 → Vulkan で同じ順）。
   どこかで失敗しても、次へ進みます
4. 最後に「終わりました」と出たら、できた results_日付.zip を送り返してください

results の中身はテキストだけです（Windows の版、GPU の名前とドライバの版、選ばれた版、誤差、時間）。
PC の名前・ユーザー名・フォルダの場所は入れていません。送る前に開いて読めます。
使い終わったらフォルダごと消してかまいません（レジストリなどには何も書きません）。

English
-------
This kit checks that RAVEN RR (an open, lightweight AI ray reconstruction: it removes ray-tracing noise) runs correctly
on this PC's GPU with no manual fixes. Nothing is installed. It takes about 5-10 minutes.

1. Save your work and close games or other heavy apps (it is the first run on this GPU; if the GPU stopped, the
   screen could freeze for a few seconds until Windows resets the driver).
2. Double-click run_check.bat in the unpacked folder. If SmartScreen says "Windows protected your PC" (the exe files
   are not signed), click "More info" -> "Run anyway".
3. It goes through: capability query -> D3D12 1 frame -> 64 frames -> timing -> the same on Vulkan. A failed step does
   not stop the others.
4. When it says "Done", send back the results_<date>.zip it made.

The results are text only (Windows version, GPU name and driver version, the chosen version, errors against the
reference, timings). They contain no PC name, user name or folder path. Delete the folder when done; nothing else is
written on the PC.

Contents: pass_run.exe (Vulkan), pass_run_d3d12.exe (D3D12), spv\ and dxil\ (shaders), ref\ (RAVEN RR model v1.1 weights and
one 64-frame reference scene, 640x360).
