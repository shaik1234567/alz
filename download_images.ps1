$py = "C:\Users\hp\Desktop\alz\backend\.venv\Scripts\python.exe"
$raw = "C:\Users\hp\Desktop\alz\datasets_raw"
New-Item -ItemType Directory -Force -Path $raw | Out-Null
$sets = @(
  "uraninjo/augmented-alzheimer-mri-dataset-v2",
  "uraninjo/augmented-alzheimer-mri-dataset",
  "aryansinghal10/alzheimers-multiclass-dataset-equal-and-augmented",
  "ninadaithal/imagesoasis"
)
foreach ($s in $sets) {
  $name = ($s -split "/")[1]
  $dest = Join-Path $raw $name
  New-Item -ItemType Directory -Force -Path $dest | Out-Null
  Write-Host "=== Downloading $s ==="
  & $py -m kaggle datasets download -d $s -p $dest --unzip
  Write-Host "=== Done $s ==="
}
Write-Host "ALL_IMAGE_DOWNLOADS_COMPLETE"
