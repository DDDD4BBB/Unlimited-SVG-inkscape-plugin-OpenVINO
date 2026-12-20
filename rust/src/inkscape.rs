mod geometry;
mod model_svg;

use std::{
    collections::HashSet,
    fs::File,
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use clap::{Args, Parser};
use roxmltree::{Document, Node, ParsingOptions};

use crate::{Control, Profile, engine, preprocess};
use geometry::ImageGeometry;

const SVG: &str = "http://www.w3.org/2000/svg";
const XLINK: &str = "http://www.w3.org/1999/xlink";
const XML: &str = "http://www.w3.org/XML/1998/namespace";
const INKSCAPE: &str = "http://www.inkscape.org/namespaces/inkscape";
const MAX_DOCUMENT: usize = 96 * 1024 * 1024;
const MAX_PNG: usize = 32 * 1024 * 1024;

#[derive(Args)]
pub(crate) struct Options {
    #[arg(long = "id")]
    ids: Vec<String>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    keep_original: bool,
    #[arg(long, value_enum, default_value = "fp16")]
    profile: Profile,
    #[arg(long, default_value = "auto")]
    device: String,
    #[arg(long, default_value_t = 30000, value_parser = clap::value_parser!(u32).range(1..=30000))]
    limit: u32,
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u64).range(1..))]
    timeout: u64,
    #[arg(long)]
    artifacts: Option<PathBuf>,
    #[arg(value_name = "SVG")]
    document: Option<PathBuf>,
}

#[derive(Parser)]
struct ExtensionCli {
    #[command(flatten)]
    options: Options,
}

pub(crate) fn installed() -> Result<()> {
    crate::native::watch_extension_host()?;
    let exe = std::env::current_exe()?;
    let dir = exe
        .parent()
        .context("Не удалось определить каталог эффекта Inkscape")?;
    let options = ExtensionCli::parse().options;
    run(options, Some(dir))
}

pub(crate) fn run(options: Options, installed_dir: Option<&Path>) -> Result<()> {
    ensure!(
        options.ids.len() == 1,
        "Выделите одно встроенное изображение PNG"
    );
    let device = if let Some(dir) = installed_dir {
        let report_file = File::open(dir.join("devices.json"))
            .context("Запустите установщик, чтобы проверить устройства OpenVINO")?;
        let checked: Vec<engine::DeviceCheck> = serde_json::from_reader(report_file)?;
        checked
            .into_iter()
            .find(|device| {
                (options.device == "auto" || options.device == device.id)
                    && device.checks.iter().any(|check| {
                        check.profile == options.profile && check.error.is_none()
                    })
            })
            .with_context(|| format!(
                "Устройство {} не прошло проверку профиля {}. Выберите совместимое устройство или снова запустите установщик.",
                options.device, options.profile.name()
            ))?
            .id
    } else {
        options.device
    };
    let mut source = String::new();
    let mut reader: Box<dyn Read> = match options.document.as_deref() {
        Some(path) if path != Path::new("-") => Box::new(
            File::open(path).with_context(|| format!("Не удалось открыть {}", path.display()))?,
        ),
        _ => Box::new(io::stdin().lock()),
    };
    reader
        .by_ref()
        .take(MAX_DOCUMENT as u64 + 1)
        .read_to_string(&mut source)
        .context("Не удалось прочитать SVG в UTF-8")?;
    let control = Control::new(Some(options.timeout))?;
    let output = effect(
        &source,
        &options.ids[0],
        options.keep_original,
        |canvas, placement| {
            let configured = installed_dir.map(|dir| dir.join("artifacts.txt"));
            let path = match (options.artifacts, configured) {
                (Some(path), _) => path,
                (None, Some(file)) => PathBuf::from(
                    std::fs::read_to_string(&file)
                        .with_context(|| format!("Не удалось прочитать {}", file.display()))?
                        .trim(),
                ),
                (None, None) => PathBuf::from("artifacts"),
            };
            if let Some(dir) = installed_dir {
                openvino_sys::library::load_from(dir.join("openvino_c.dll"))
                    .map_err(|e| anyhow::anyhow!("Не удалось загрузить OpenVINO: {e}"))?;
            }
            let source_path = options
                .document
                .as_deref()
                .unwrap_or_else(|| Path::new("Inkscape"));
            engine::vectorize_embedded(
                &path,
                engine::ModelOptions {
                    profile: options.profile,
                    device: &device,
                    limit: options.limit as usize,
                },
                source_path,
                canvas,
                placement,
                &control,
            )
        },
    )?;
    control.check()?;
    if installed_dir.is_some() {
        return crate::native::write_extension_output(&output);
    }
    let mut stdout = io::stdout().lock();
    stdout.write_all(output.as_bytes())?;
    stdout.flush()?;
    Ok(())
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\r', "&#13;")
        .replace('\n', "&#10;")
        .replace('\t', "&#9;")
}

fn parse_document(source: &str) -> Result<Document<'_>> {
    ensure!(
        source.len() <= MAX_DOCUMENT,
        "Документ Inkscape превышает 96 МиБ"
    );
    let doc = Document::parse_with_options(
        source,
        ParsingOptions {
            allow_dtd: false,
            nodes_limit: 500_000,
            ..ParsingOptions::default()
        },
    )
    .context("Не удалось разобрать документ SVG")?;
    ensure!(
        doc.root_element().has_tag_name((SVG, "svg")),
        "Ожидался документ SVG"
    );
    Ok(doc)
}

fn embedded_png(node: Node<'_, '_>) -> Result<Vec<u8>> {
    ensure!(
        node.has_tag_name((SVG, "image")),
        "Выделенный объект должен быть встроенным PNG"
    );
    let link = node
        .attribute("href")
        .or_else(|| node.attribute((XLINK, "href")))
        .context("У изображения отсутствуют данные PNG")?;
    let data = link.strip_prefix("data:image/png;base64,").context(
        "Требуется встроенный PNG. Для связанного файла сначала выполните встраивание в Inkscape",
    )?;
    let mut encoded = Vec::new();
    for byte in data.bytes().filter(|b| !b.is_ascii_whitespace()) {
        ensure!(
            encoded.len() < MAX_PNG.div_ceil(3) * 4,
            "Встроенный PNG превышает 32 МиБ"
        );
        encoded.push(byte);
    }
    let png = base64::decode(&encoded).context("Повреждённые данные base64 у PNG")?;
    ensure!(
        png.len() <= MAX_PNG && png.starts_with(b"\x89PNG\r\n\x1a\n"),
        "Повреждённые данные PNG"
    );
    Ok(png)
}

fn check_image_style(node: Node<'_, '_>) -> Result<()> {
    ensure!(
        !node
            .ancestors()
            .any(|n| n.attribute("mask").is_some_and(|s| s.trim() != "none")
                || n.attribute("style")
                    .is_some_and(
                        |style| style.split(';').any(|d| d.split_once(':').is_some_and(
                            |(key, value)| key.trim() == "mask" && value.trim() != "none"
                        ))
                    )),
        "Изображения в маске пока не поддерживаются"
    );
    ensure!(
        !["clip-path", "filter", "opacity"]
            .iter()
            .any(|name| node.attribute(*name).is_some()),
        "Снимите обтравку, фильтр или прозрачность с PNG перед векторизацией"
    );
    ensure!(
        node.attribute("class").is_none(),
        "Размеры PNG, заданные CSS-классом, не поддерживаются"
    );
    if let Some(style) = node.attribute("style") {
        ensure!(
            style
                .split(';')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .all(|decl| decl
                    .split_once(':')
                    .is_some_and(|(name, _)| matches!(name.trim(), "image-rendering" | "display"))),
            "Стиль PNG содержит неподдерживаемые свойства"
        );
    }
    ensure!(
        node.parent_element()
            .is_some_and(|p| matches!(p.tag_name().name(), "g" | "svg" | "a")),
        "Изображение должно находиться на холсте или в группе"
    );
    Ok(())
}

fn unique_prefix(doc: &Document<'_>) -> String {
    let used: HashSet<_> = doc
        .descendants()
        .filter_map(|n| n.attribute("id"))
        .collect();
    for n in 1.. {
        let id = format!("unlimited-svg-{n}");
        let prefix = format!("{id}-");
        if !used.contains(id.as_str()) && !used.iter().any(|s| s.starts_with(&prefix)) {
            return id;
        }
    }
    unreachable!()
}

fn effect(
    source: &str,
    id: &str,
    keep_original: bool,
    infer: impl FnOnce(&image::RgbImage, preprocess::Placement) -> Result<String>,
) -> Result<String> {
    let doc = parse_document(source)?;
    let mut selected = doc.descendants().filter(|n| n.attribute("id") == Some(id));
    let original = selected
        .next()
        .context("Выбранное изображение отсутствует в документе")?;
    ensure!(
        selected.next().is_none(),
        "ID выбранного объекта встречается более одного раза"
    );
    let png = embedded_png(original)?;
    check_image_style(original)?;
    let geometry = ImageGeometry::from_node(original)?;
    let (canvas, placement, source_size) =
        preprocess::prepare_embedded(&png).context("Не удалось подготовить встроенный PNG")?;
    let prefix = unique_prefix(&doc);
    let svg = infer(&canvas, placement)?;
    let (view, contents) = model_svg::clean(&svg, &prefix)?;
    let (clip, [sx, sy, dx, dy]) = geometry.mapping(view, &placement, source_size)?;
    let transform = geometry
        .transform
        .map(|t| format!(" transform=\"{}\"", escape(t)))
        .unwrap_or_default();
    let group = format!(
        "\n<g xmlns=\"{SVG}\" xmlns:xlink=\"{XLINK}\" xmlns:inkscape=\"{INKSCAPE}\" id=\"{prefix}\" inkscape:label=\"Unlimited-SVG\"{transform}>\n\
         <defs><clipPath id=\"{prefix}-viewport\" clipPathUnits=\"userSpaceOnUse\"><rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"/></clipPath></defs>\n\
         <g clip-path=\"url(#{prefix}-viewport)\" fill=\"black\" stroke=\"none\"><g transform=\"matrix({sx} 0 0 {sy} {dx} {dy})\">{contents}</g></g>\n</g>",
        clip.x, clip.y, clip.w, clip.h
    );

    let at = original.range().end;
    let mut result = String::with_capacity(source.len() + group.len());
    if keep_original {
        result.push_str(&source[..at]);
    } else if let Some(style) = original
        .attributes()
        .find(|a| a.name() == "style" && a.namespace().is_none())
    {
        let value = style.range_value();
        result.push_str(&source[..value.end]);
        result.push_str(";display:none!important");
        result.push_str(&source[value.end..at]);
    } else {
        let insert = original
            .attributes()
            .find(|a| a.name() == "id" && a.namespace().is_none())
            .context("У выбранного изображения отсутствует ID")?
            .range()
            .end;
        result.push_str(&source[..insert]);
        result.push_str(" style=\"display:none\"");
        result.push_str(&source[insert..at]);
    }
    result.push_str(&group);
    result.push_str(&source[at..]);
    parse_document(&result).context("Не удалось проверить документ с новой группой")?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn document(extra: &str) -> String {
        let mut bytes = Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(4, 2)
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        let data = base64::encode(bytes.into_inner());
        format!(
            r#"<svg xmlns="{SVG}" xmlns:xlink="{XLINK}" xmlns:inkscape="{INKSCAPE}">
          <metadata id="metadata">Кириллица</metadata>
          <g id="outer" transform="translate(40 50)">
            <g id="inner" transform="rotate(15)">
              <image id="png" x="1in" y="12pt" width="100" height="100"
                     transform="scale(-1 1)" {extra} xlink:href="data:image/png;base64,{data}"/>
              <path id="unlimited-svg-1-ref-1" d="M1 1h2"/>
            </g>
          </g>
        </svg>"#
        )
    }

    const FRAME: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">
      <defs><linearGradient id="paint"><stop offset="0" stop-color="red"/></linearGradient>
        <clipPath id="frame"><rect x="0" y="256" width="1024" height="512"/></clipPath></defs>
      <path d="M0 256H1024V768H0Z" fill="url(#paint)" clip-path="url(#frame)"/>
    </svg>"##;

    fn by_id<'a, 'input>(doc: &'a Document<'input>, id: &str) -> Node<'a, 'input> {
        doc.descendants()
            .find(|n| n.attribute("id") == Some(id))
            .unwrap()
    }

    #[test]
    fn fits_the_padded_frame_and_preserves_sibling_and_metadata() {
        let source = document(r#"style="image-rendering:optimizeQuality""#);
        let edited = effect(&source, "png", true, |_, placement| {
            assert_eq!(
                (placement.width, placement.height, placement.x, placement.y),
                (2048, 1024, 0, 512)
            );
            Ok(FRAME.to_owned())
        })
        .unwrap();
        let a = parse_document(&source).unwrap();
        let b = parse_document(&edited).unwrap();
        let original = by_id(&b, "png");
        assert_eq!(&source[by_id(&a, "png").range()], &edited[original.range()]);
        assert_eq!(by_id(&b, "metadata").text(), Some("Кириллица"));
        let inserted = by_id(&b, "unlimited-svg-2");
        assert_eq!(original.next_sibling_element(), Some(inserted));
        assert_eq!(
            inserted.parent_element().unwrap().attribute("id"),
            Some("inner")
        );
        assert_eq!(inserted.attribute("transform"), Some("scale(-1 1)"));
        let clip = by_id(&b, "unlimited-svg-2-viewport")
            .first_element_child()
            .unwrap();
        assert_eq!(
            (
                clip.attribute("x"),
                clip.attribute("y"),
                clip.attribute("width"),
                clip.attribute("height")
            ),
            (Some("96"), Some("41"), Some("100"), Some("50"))
        );
        let generated_path = inserted
            .descendants()
            .find(|n| n.has_tag_name((SVG, "path")))
            .unwrap();
        assert_eq!(
            generated_path.attribute("fill"),
            Some("url(#unlimited-svg-2-ref-1)")
        );
        assert_eq!(
            generated_path.attribute("clip-path"),
            Some("url(#unlimited-svg-2-ref-2)")
        );
        let matrix = generated_path
            .ancestors()
            .nth(2)
            .unwrap()
            .attribute("transform")
            .unwrap();
        assert_eq!(matrix, "matrix(0.09765625 0 0 0.09765625 96 16)");
    }

    #[test]
    fn handles_content_viewbox_slice_and_hides_only_when_requested() {
        let svg =
            r#"<svg viewBox="40 30 400 200"><rect x="40" y="30" width="400" height="200"/></svg>"#;
        let source = document(r#"preserveAspectRatio="xMaxYMid slice""#);
        let edited = effect(&source, "png", false, |_, _| Ok(svg.to_owned())).unwrap();
        let doc = parse_document(&edited).unwrap();
        assert_eq!(by_id(&doc, "png").attribute("style"), Some("display:none"));
        assert!(
            by_id(&doc, "png")
                .attribute((XLINK, "href"))
                .unwrap()
                .starts_with("data:image/png")
        );
        let bounds = by_id(&doc, "unlimited-svg-2-viewport")
            .first_element_child()
            .unwrap();
        assert_eq!(bounds.attribute("width"), Some("100"));
        assert_eq!(bounds.attribute("height"), Some("100"));
        assert!(edited.contains("matrix(0.5 0 0 0.5 -24 1)"));
    }

    #[test]
    fn rejects_invalid_selection_and_unsafe_svg() {
        let source = document("");
        let unexpected = |_: &image::RgbImage, _: preprocess::Placement| -> Result<String> {
            panic!("inference must not run for invalid selection");
        };
        assert!(effect(&source, "inner", true, unexpected).is_err());
        assert!(effect(&document(r#"mask="url(#mask)""#), "png", true, unexpected).is_err());
        assert!(
            effect(
                &source.replace("data:image/png;base64,", "file:///"),
                "png",
                true,
                unexpected
            )
            .is_err()
        );
        let unsafe_content = [
            r#"<script/>"#,
            r#"<image href="https://example.com/image.png"/>"#,
            r#"<path onclick="alert(1)" d="M0 0Z"/>"#,
            r#"<path fill="url(https://example.com/image.svg)" d="M0 0Z"/>"#,
            r##"<use id="cycle" href="#cycle"/>"##,
        ];
        for content in unsafe_content {
            let svg = format!(r#"<svg viewBox="0 0 1024 1024">{content}</svg>"#);
            assert!(model_svg::clean(&svg, "ids").is_err(), "{content}");
        }
    }
}
