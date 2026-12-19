use anyhow::{Context, Result, ensure};
use roxmltree::{Document, ParsingOptions};

pub fn extract(raw: &str) -> Result<&str> {
    let start = raw
        .match_indices("<svg")
        .find_map(|(i, _)| {
            raw.as_bytes()
                .get(i + 4)
                .filter(|b| b.is_ascii_whitespace() || **b == b'>')
                .map(|_| i)
        })
        .context("Incomplete SVG")?;
    let tail = &raw[start..];
    let end = tail.find("</svg>").context("Incomplete SVG")? + "</svg>".len();
    let svg = &tail[..end];
    let doc = Document::parse_with_options(
        svg,
        ParsingOptions {
            allow_dtd: false,
            nodes_limit: 100_000,
            ..ParsingOptions::default()
        },
    )
    .context("Malformed SVG")?;
    ensure!(
        doc.root_element().tag_name().name() == "svg",
        "Expected an SVG document"
    );
    for node in doc.descendants().filter(|n| n.is_element()) {
        let tag = node.tag_name().name().to_ascii_lowercase();
        ensure!(
            !matches!(tag.as_str(), "script" | "image" | "foreignobject" | "style"),
            "Unsupported SVG element {tag}"
        );
        for attr in node.attributes() {
            let name = attr.name().to_ascii_lowercase();
            let value = attr.value();
            ensure!(
                !name.starts_with("on") && (name != "href" || value.starts_with('#')),
                "Unsupported attribute {name}"
            );
            ensure!(
                value
                    .to_ascii_lowercase()
                    .split("url(")
                    .skip(1)
                    .all(|s| s.starts_with('#')),
                "External SVG reference"
            );
        }
    }
    Ok(svg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_svg_with_local_reference() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg"><g fill="url(#ink)"/></svg>"##;
        assert_eq!(extract(&format!("answer\n{svg}")).unwrap(), svg);
        assert!(extract("<svg><g></svg>").is_err());
        assert!(extract("<svg><g>").is_err());
        assert!(extract(r#"<svg><use href="file:///example.svg"/></svg>"#).is_err());
    }
}
