# Unlimited-SVG для Inkscape

Расширение для Windows x64 превращает выделенный встроенный PNG в группу редактируемых SVG-контуров на том же месте. Исходный PNG сохраняется в документе. Rust запускает модель Baidu Unlimited-SVG локально через OpenVINO. Доступны FP16 и INT8.

## Установка

1. Скачайте Windows-архив из [Releases](https://github.com/DDDD4BBB/Unlimited-SVG-inkscape-plugin-OpenVINO/releases). Нужны Inkscape 1.4.4, PowerShell 7, Microsoft Visual C++ Redistributable x64 и актуальный драйвер Intel Graphics.
2. Подготовьте OpenVINO-артефакты по инструкции ниже. Закройте Inkscape, распакуйте архив и запустите `./inkscape/install.ps1 -Artifacts 'C:/путь/к/artifacts'` из архива.
3. Откройте Inkscape, выделите один встроенный PNG и выберите **Расширения → Unlimited-SVG → Векторизовать через Unlimited-SVG**. Выберите устройство и профиль, затем нажмите **Применить**.

При установке проверяются оба профиля на каждом GPU из списка OpenVINO. Проверка выполняет энкодер, префикс и шаг декодера на синтетическом изображении. Диалог Inkscape предлагает только GPU, успешно выполнившие хотя бы один профиль, и показывает совместимые профили рядом с именем устройства. После смены GPU или драйвера снова запустите установщик. Декодер этого выпуска использует OpenCL-ядра Intel GPU.

### Подготовка модели

Веса и OpenVINO IR хранятся отдельно. Для экспорта нужны Python 3.12 и [uv](https://docs.astral.sh/uv/). Выполните команды из корня исходного репозитория.

```powershell
Set-Location ov
uv sync --locked
uv run --locked --with requests python ../python/download.py
uv run --locked python export_vision.py
uv run --locked python export_full.py
uv run --locked python quantize.py int8
uv run --locked python export_rust.py
```

Укажите созданный каталог `artifacts` при установке. Python используется при подготовке модели. [Сборка Rust CLI и команды проверки](https://github.com/DDDD4BBB/Unlimited-SVG-inkscape-plugin-OpenVINO/blob/codex/inkscape-exit/rust/README.md)

## Тесты на Intel Arc B580 12 ГиБ

Windows, OpenVINO 2026.5.1, драйвер Intel 32.0.101.9261. Один парный прогон на 10 PNG на профиль, лимит 30 000 токенов. Время включает весь пакет с компиляцией. VRAM декодера измерена через DXGI во время генерации.

| Профиль | Пакет, Python / Rust | Пик VRAM декодера, Python / Rust | Медиана SSIM к PNG |
|---|---:|---:|---:|
| FP16 | 206,77 / 201,51 с | 6,97 / 6,94 ГиБ | 0,8834 |
| INT8 | 357,35 / 333,28 с | 5,51 / 4,90 ГиБ | 0,8865 |

В каждом профиле Rust и Python получили одинаковые токены и SVG на всех 10 изображениях. В Inkscape 1.4.4 проверены вставка группы поверх исходного PNG и остановка расчёта при закрытии редактора. Проверку устройств прошла Arc B580 (`GPU.0`). Встроенная AMD Radeon (`GPU.1`, `gfx1103`) вернула `CL_BUILD_PROGRAM_FAILURE` на энкодере и исключена из списка. [Подробные замеры](https://github.com/DDDD4BBB/Unlimited-SVG-inkscape-plugin-OpenVINO/blob/codex/inkscape-exit/bench/stage5.md)

## Лицензия

Код этого расширения распространяется по [лицензии MIT](LICENSE). Модель [Baidu Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG/blob/63a509cb38ff64917dbc76662bf2fdf4856e47b2/LICENSE) распространяется по MIT с уведомлением Baidu. OpenVINO распространяется по [Apache-2.0](https://github.com/openvinotoolkit/openvino/blob/master/LICENSE). Лицензии сторонних компонентов входят в Windows-архив.
