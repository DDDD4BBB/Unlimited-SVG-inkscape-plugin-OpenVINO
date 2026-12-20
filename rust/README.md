# Unlimited-SVG на Rust для Windows

CLI поддерживает `fp16` и `int8` на Intel Arc B580. Оба профиля сохраняют KV-кэш в FP16. FP16 используется по умолчанию. При подготовке артефактов Python экспортирует те же stateful-графы `merged_fp16` и `merged_int8`, которые использует Python CLI. После экспорта для инференса достаточно EXE, DLL OpenVINO и каталога `artifacts`.

Из корня репозитория после [подготовки модели](../README.md#подготовка-модели) выполните следующие команды.

```powershell
& ./ov/.venv/Scripts/python.exe ov/export_rust.py
$sdk = Resolve-Path ov/.venv/Lib/site-packages/openvino
$env:PATH = "$sdk/libs;$env:PATH"
cargo build --release --locked --manifest-path rust/Cargo.toml
& ./rust/target/release/unlimited-svg.exe devices
& ./rust/target/release/unlimited-svg.exe vectorize --device GPU.0 --profile int8 --output outputs/rust-gear 'C:/images/gear.png'
```

Для сборки нужны MSVC с Windows SDK и заголовки OpenVINO. Для другого расположения SDK задайте `UNLIMITED_SVG_OPENVINO` на каталог с `include` и `libs`. Укажите каталог DLL той же версии в `PATH`. Артефакты Rust лежат в `artifacts/rust` рядом с ранее экспортированными IR. По умолчанию CLI ищет `artifacts` относительно текущего каталога. Путь можно передать через `--artifacts`. Команда `devices` проверяет прохождение модели на каждом GPU OpenVINO для FP16 и INT8. Укажите идентификатор успешно проверенного устройства через `--device`. Значение `auto` выбирает первый GPU из списка OpenVINO.

`vectorize` принимает один или несколько PNG и создаёт новый каталог `--output`. Для каждого файла сохраняются подготовленный PNG, токены, исходный ответ, диагностика и успешно разобранный SVG. Лимит по умолчанию составляет 30 000 токенов. Для диагностики используйте `--limit 128`. Код выхода 1 означает, что для части входов отсутствует корректный SVG. Код 2 означает ошибку выполнения.

`--timeout` задаёт время задачи в секундах. Ctrl+C запрашивает отмену. Активный запрос инференса отменяется и освобождается после подтверждения OpenVINO. Подготовка PNG и компиляция IR проверяют отмену между операциями. `--measure` записывает выделенную и общую видеопамять процесса в `memory.json` через DXGI с интервалом 50 мс.

Rust реализует подготовку изображений, токенизацию, префикс через openvino-rs, цикл генерации и проверку SVG. Небольшой C++ интерфейс OpenVINO обслуживает пользовательские операции GPU и загрузку начального состояния KV. Он проверяет наличие 11 ядер GateUp и 11 ядер Routed перед запуском. Каждый новый PNG получает свой префикс и состояние декодера.

## Парные замеры

Запускайте четыре процесса последовательно на одной карте. Используйте один лимит, одни файлы и одинаковый порядок. У Python и Rust одинаковый замер пика DXGI, включая компиляцию. Собранные SVG рендерятся в Inkscape после инференса.

```powershell
[string[]]$images = @(Get-ChildItem Data -Filter '*.png' | ForEach-Object FullName)
[Array]::Sort($images, [StringComparer]::Ordinal)
$runs = "outputs/stage5-$(Get-Date -Format yyyyMMdd-HHmmss)"
foreach ($p in 'fp16','int8') {
    & ./ov/.venv/Scripts/python.exe ov/bench_rust.py "merged_$p" "$runs/python-merged_$p" @images
    if ($LASTEXITCODE) { throw "Python $p failed" }
    & ./rust/target/release/unlimited-svg.exe vectorize --measure --profile $p --output "$runs/rust-merged_$p" @images
    if ($LASTEXITCODE -eq 2) { throw "Rust $p failed" }
}
& ./ov/.venv/Scripts/python.exe ov/report_rust.py --runs $runs --reports $runs
```
