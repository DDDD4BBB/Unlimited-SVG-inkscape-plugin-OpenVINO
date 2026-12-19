use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, bail, ensure};
use roxmltree::{Document, Node, NodeId, ParsingOptions};
use svgtypes::ViewBox;

use super::{SVG, XLINK, XML, escape};

const ELEMENTS: &[&str] = &[
    "svg",
    "g",
    "defs",
    "path",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polygon",
    "polyline",
    "text",
    "tspan",
    "title",
    "desc",
    "use",
    "linearGradient",
    "radialGradient",
    "stop",
    "clipPath",
    "pattern",
    "mask",
    "filter",
    "feGaussianBlur",
];
const PRESENTATION: &[&str] = &[
    "fill",
    "fill-rule",
    "fill-opacity",
    "stroke",
    "stroke-width",
    "stroke-opacity",
    "stroke-linecap",
    "stroke-linejoin",
    "stroke-miterlimit",
    "stroke-dasharray",
    "stroke-dashoffset",
    "clip-path",
    "clip-rule",
    "mask",
    "filter",
    "color",
    "opacity",
    "display",
    "visibility",
    "font-family",
    "font-size",
    "font-style",
    "font-weight",
    "text-anchor",
    "letter-spacing",
    "dominant-baseline",
    "alignment-baseline",
    "baseline-shift",
    "stop-color",
    "stop-opacity",
    "paint-order",
    "vector-effect",
    "shape-rendering",
    "text-rendering",
];
const GEOMETRY: &[&str] = &[
    "transform",
    "d",
    "points",
    "x",
    "y",
    "x1",
    "y1",
    "x2",
    "y2",
    "dx",
    "dy",
    "width",
    "height",
    "rx",
    "ry",
    "cx",
    "cy",
    "r",
    "fx",
    "fy",
    "fr",
    "viewBox",
    "preserveAspectRatio",
    "offset",
    "gradientUnits",
    "gradientTransform",
    "spreadMethod",
    "clipPathUnits",
    "patternUnits",
    "patternContentUnits",
    "patternTransform",
    "maskUnits",
    "maskContentUnits",
    "filterUnits",
    "primitiveUnits",
    "stdDeviation",
    "in",
    "result",
    "textLength",
    "lengthAdjust",
    "data-ocr",
];

type Ids<'a, 'input> = HashMap<&'a str, (Node<'a, 'input>, String)>;

fn local_id(value: &str) -> Result<&str> {
    let id = value
        .strip_prefix('#')
        .context("SVG модели содержит внешнюю ссылку")?;
    ensure!(
        !id.is_empty()
            && id
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | ':')),
        "Недопустимый ID ссылки в SVG модели"
    );
    Ok(id)
}

fn lookup<'m, 'a, 'input>(
    ids: &'m Ids<'a, 'input>,
    id: &str,
) -> Result<(Node<'a, 'input>, &'m str)> {
    let (target, renamed) = ids
        .get(id)
        .with_context(|| format!("В SVG модели нет цели ссылки #{id}"))?;
    Ok((*target, renamed))
}

fn property<'a, 'input>(
    name: &str,
    value: &str,
    ids: &Ids<'a, 'input>,
    refs: &mut Vec<Node<'a, 'input>>,
) -> Result<String> {
    let value = value.trim();
    let lower = value.to_ascii_lowercase();
    ensure!(
        !lower.contains(['\\', '@', ';', '{', '}']) && !lower.contains("/*"),
        "Недопустимое значение {name} в SVG модели"
    );
    if lower.starts_with("url(") {
        ensure!(
            matches!(name, "fill" | "stroke" | "clip-path" | "filter" | "mask"),
            "Ссылка в недопустимом атрибуте {name}"
        );
        let link = value[4..]
            .strip_suffix(')')
            .context("Некорректная ссылка url()")?
            .trim();
        let unquoted = link
            .strip_prefix('"')
            .and_then(|v| v.strip_suffix('"'))
            .or_else(|| link.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')))
            .unwrap_or(link);
        let (target, renamed) = lookup(ids, local_id(unquoted)?)?;
        refs.push(target);
        return Ok(format!("url(#{renamed})"));
    }
    // Outside a local url() only plain presentation values and color functions are supported.
    ensure!(
        !lower.contains("url")
            && (!lower.contains('(')
                || (matches!(name, "fill" | "stroke" | "color" | "stop-color")
                    && ["rgb(", "rgba(", "hsl(", "hsla("]
                        .iter()
                        .any(|prefix| lower.starts_with(prefix))
                    && lower.bytes().filter(|&b| b == b'(' || b == b')').count() == 2
                    && lower.ends_with(')'))),
        "Недопустимая функция в {name}"
    );
    Ok(value.to_owned())
}

fn attributes<'a, 'input>(
    node: Node<'a, 'input>,
    ids: &Ids<'a, 'input>,
    refs: &mut Vec<Node<'a, 'input>>,
    out: &mut String,
) -> Result<()> {
    let tag = node.tag_name().name();
    for attr in node.attributes() {
        let name = attr.name();
        let value = attr.value();
        let (key, safe) = match (attr.namespace(), name) {
            (None, "id") => ("id", lookup(ids, value)?.1.to_owned()),
            (None | Some(XLINK), "href")
                if matches!(tag, "use" | "linearGradient" | "radialGradient" | "pattern") =>
            {
                let (target, renamed) = lookup(ids, local_id(value)?)?;
                refs.push(target);
                (
                    if attr.namespace().is_some() {
                        "xlink:href"
                    } else {
                        "href"
                    },
                    format!("#{renamed}"),
                )
            }
            (Some(XML), "space") if matches!(value, "default" | "preserve") => {
                ("xml:space", value.to_owned())
            }
            (None, "style") => {
                let mut style = String::new();
                for decl in value.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                    let (key, value) = decl
                        .split_once(':')
                        .context("Некорректный CSS в SVG модели")?;
                    let key = key.trim();
                    ensure!(
                        PRESENTATION.contains(&key),
                        "Неподдерживаемое CSS-свойство {key}"
                    );
                    let val = property(key, value, ids, refs)?;
                    style.push_str(&format!("{key}:{val};"));
                }
                ("style", style)
            }
            (None, key) if PRESENTATION.contains(&key) => (key, property(key, value, ids, refs)?),
            (None, key) if GEOMETRY.contains(&key) => {
                if node == node.document().root_element()
                    && matches!(
                        key,
                        "x" | "y" | "width" | "height" | "viewBox" | "preserveAspectRatio"
                    )
                {
                    continue;
                }
                (key, value.to_owned())
            }
            _ => bail!("Неподдерживаемый атрибут {name} в SVG модели"),
        };
        out.push_str(&format!(" {key}=\"{}\"", escape(&safe)));
    }
    Ok(())
}

fn emit<'a, 'input>(
    node: Node<'a, 'input>,
    ids: &Ids<'a, 'input>,
    edges: &mut HashMap<NodeId, Vec<NodeId>>,
    out: &mut String,
) -> Result<()> {
    let root = node == node.document().root_element();
    let tag = if root { "g" } else { node.tag_name().name() };
    out.push_str(&format!("<{tag}"));
    let mut refs = Vec::new();
    attributes(node, ids, &mut refs, out)?;
    let targets = refs
        .into_iter()
        .chain(node.children().filter(Node::is_element))
        .map(|n| n.id());
    edges.insert(node.id(), targets.collect());
    out.push('>');
    for child in node.children() {
        if child.is_element() {
            emit(child, ids, edges, out)?;
        } else if let Some(text) = child.text().filter(|_| child.is_text()) {
            out.push_str(&escape(text));
        }
    }
    out.push_str(&format!("</{tag}>"));
    Ok(())
}

fn expanded_nodes(
    id: NodeId,
    depth: usize,
    edges: &HashMap<NodeId, Vec<NodeId>>,
    seen: &mut HashSet<NodeId>,
    cached: &mut HashMap<NodeId, (usize, usize)>,
) -> Result<(usize, usize)> {
    ensure!(depth <= 48, "Слишком глубокие ссылки в SVG модели");
    if let Some(&(count, height)) = cached.get(&id) {
        ensure!(depth + height <= 48, "Слишком глубокие ссылки в SVG модели");
        return Ok((count, height));
    }
    ensure!(seen.insert(id), "Циклическая ссылка в SVG модели");
    let (mut count, mut height) = (1, 0);
    for &child in &edges[&id] {
        let (n, h) = expanded_nodes(child, depth + 1, edges, seen, cached)?;
        count += n;
        height = height.max(h + 1);
        ensure!(
            count <= 200_000,
            "Слишком много объектов после раскрытия ссылок SVG"
        );
    }
    seen.remove(&id);
    cached.insert(id, (count, height));
    Ok((count, height))
}

pub(super) fn clean(svg: &str, prefix: &str) -> Result<(ViewBox, String)> {
    ensure!(svg.len() <= 2 * 1024 * 1024, "SVG модели слишком большой");
    let doc = Document::parse_with_options(
        svg,
        ParsingOptions {
            allow_dtd: false,
            nodes_limit: 20_000,
            ..ParsingOptions::default()
        },
    )
    .context("Некорректный XML в SVG модели")?;
    let root = doc.root_element();
    ensure!(
        root.tag_name().name() == "svg",
        "Ожидался корневой элемент svg"
    );
    let view: ViewBox = root
        .attribute("viewBox")
        .context("У SVG модели отсутствует viewBox")?
        .parse()
        .context("Некорректный viewBox модели")?;
    ensure!(
        [view.x, view.y, view.w, view.h]
            .into_iter()
            .all(f64::is_finite)
            && view.w > 0.0
            && view.h > 0.0,
        "Некорректный viewBox модели"
    );
    let mut ids = Ids::new();
    let mut drawable = false;
    for node in doc.descendants() {
        ensure!(!node.is_pi(), "Инструкция обработки в SVG модели");
        if !node.is_element() {
            continue;
        }
        let tag = node.tag_name();
        ensure!(
            matches!(tag.namespace(), None | Some(SVG)) && ELEMENTS.contains(&tag.name()),
            "Неподдерживаемый элемент <{}> в SVG модели",
            tag.name()
        );
        ensure!(
            tag.name() != "svg" || node == root,
            "Вложенный svg в выводе модели"
        );
        ensure!(
            node.ancestors().take(33).count() <= 32,
            "Слишком глубокий SVG модели"
        );
        if let Some(id) = node.attribute("id") {
            let renamed = format!("{prefix}-ref-{}", ids.len() + 1);
            ensure!(
                !id.is_empty() && ids.insert(id, (node, renamed)).is_none(),
                "Повторяющийся или пустой ID в SVG модели"
            );
        }
        drawable |= matches!(
            tag.name(),
            "path"
                | "rect"
                | "circle"
                | "ellipse"
                | "line"
                | "polygon"
                | "polyline"
                | "text"
                | "use"
        ) && !node.ancestors().any(|n| n.tag_name().name() == "defs");
    }
    ensure!(drawable, "SVG модели не содержит редактируемых объектов");
    let mut output = String::new();
    let mut edges = HashMap::new();
    emit(root, &ids, &mut edges, &mut output)?;
    expanded_nodes(
        root.id(),
        0,
        &edges,
        &mut HashSet::new(),
        &mut HashMap::new(),
    )?;
    Ok((view, output))
}
