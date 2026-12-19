use anyhow::{Context, Result, bail, ensure};
use roxmltree::Node;
use svgtypes::{Align, AspectRatio, Length, LengthUnit, Transform, ViewBox};

use crate::preprocess::{Placement, SIZE};

#[derive(Clone, Copy, Debug)]
pub(super) struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

fn absolute(node: Node<'_, '_>, name: &str, default: Option<f64>) -> Result<f64> {
    let Some(value) = node.attribute(name) else {
        return default.with_context(|| format!("У PNG отсутствует размер {name}"));
    };
    let length: Length = value
        .parse()
        .with_context(|| format!("Некорректное значение {name}"))?;
    let factor = match length.unit {
        LengthUnit::None | LengthUnit::Px => 1.0,
        LengthUnit::In => 96.0,
        LengthUnit::Cm => 96.0 / 2.54,
        LengthUnit::Mm => 96.0 / 25.4,
        LengthUnit::Pt => 96.0 / 72.0,
        LengthUnit::Pc => 16.0,
        _ => bail!("Размер {name} должен быть задан в абсолютных единицах"),
    };
    let result = length.number * factor;
    ensure!(result.is_finite(), "Некорректное значение {name}");
    Ok(result)
}

pub(super) struct ImageGeometry<'a> {
    viewport: Rect,
    aspect: AspectRatio,
    pub transform: Option<&'a str>,
}

impl<'a> ImageGeometry<'a> {
    pub fn from_node(image: Node<'a, '_>) -> Result<Self> {
        let viewport = Rect {
            x: absolute(image, "x", Some(0.0))?,
            y: absolute(image, "y", Some(0.0))?,
            w: absolute(image, "width", None)?,
            h: absolute(image, "height", None)?,
        };
        ensure!(
            viewport.w > 0.0 && viewport.h > 0.0,
            "Ширина и высота PNG должны быть положительными"
        );
        let aspect = image
            .attribute("preserveAspectRatio")
            .map(str::parse)
            .transpose()
            .context("Некорректный preserveAspectRatio")?
            .unwrap_or_default();
        let transform = image.attribute("transform");
        if let Some(value) = transform {
            let t: Transform = value
                .parse()
                .context("Некорректный transform у изображения")?;
            let det = t.a * t.d - t.b * t.c;
            ensure!(
                [t.a, t.b, t.c, t.d, t.e, t.f, det]
                    .into_iter()
                    .all(f64::is_finite)
                    && det != 0.0,
                "Вырожденное преобразование изображения"
            );
        }
        Ok(Self {
            viewport,
            aspect,
            transform,
        })
    }

    fn image_rect(&self, source: (u32, u32)) -> Rect {
        let Rect { x, y, w, h } = self.viewport;
        if self.aspect.align == Align::None {
            return self.viewport;
        }
        let (sw, sh) = (f64::from(source.0), f64::from(source.1));
        let scale = if self.aspect.slice {
            (w / sw).max(h / sh)
        } else {
            (w / sw).min(h / sh)
        };
        let (iw, ih) = (sw * scale, sh * scale);
        let (ax, ay) = match self.aspect.align {
            Align::None | Align::XMinYMin => (0.0, 0.0),
            Align::XMidYMin => (0.5, 0.0),
            Align::XMaxYMin => (1.0, 0.0),
            Align::XMinYMid => (0.0, 0.5),
            Align::XMidYMid => (0.5, 0.5),
            Align::XMaxYMid => (1.0, 0.5),
            Align::XMinYMax => (0.0, 1.0),
            Align::XMidYMax => (0.5, 1.0),
            Align::XMaxYMax => (1.0, 1.0),
        };
        Rect {
            x: x + (w - iw) * ax,
            y: y + (h - ih) * ay,
            w: iw,
            h: ih,
        }
    }

    pub fn mapping(
        &self,
        view: ViewBox,
        fit: &Placement,
        source: (u32, u32),
    ) -> Result<(Rect, [f64; 4])> {
        let img = self.image_rect(source);
        let clip = if self.aspect.slice {
            self.viewport
        } else {
            img
        };
        let canvas = SIZE as f64;
        let content = if view.w == view.h {
            // Both current profiles express their SVG in the padded square.
            Rect {
                x: view.x + f64::from(fit.x) / canvas * view.w,
                y: view.y + f64::from(fit.y) / canvas * view.h,
                w: f64::from(fit.width) / canvas * view.w,
                h: f64::from(fit.height) / canvas * view.h,
            }
        } else {
            let ratio = view.w / view.h;
            let expected = f64::from(fit.width) / f64::from(fit.height);
            ensure!(
                (ratio / expected - 1.0).abs() <= 0.01,
                "Пропорции SVG модели не совпадают с холстом или PNG"
            );
            Rect {
                x: view.x,
                y: view.y,
                w: view.w,
                h: view.h,
            }
        };
        let (sx, sy) = (img.w / content.w, img.h / content.h);
        let matrix = [sx, sy, img.x - content.x * sx, img.y - content.y * sy];
        ensure!(
            matrix.into_iter().all(f64::is_finite) && sx > 0.0 && sy > 0.0,
            "Координаты SVG выходят за допустимый диапазон"
        );
        Ok((clip, matrix))
    }
}
