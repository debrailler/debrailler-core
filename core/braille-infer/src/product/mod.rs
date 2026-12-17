//! Selected normalization/recovery reader. Independent of research caches and labels.
//! The legacy entry points are unchanged; dictionary assistance is a separate layer.
pub mod geometry;
pub mod normalize;
pub mod selection;
pub mod shading;

use crate::{Canonical, Gray, Model, OwnedMaps, preprocess, runner, scale};
use braille_core::{DecodeParams, Head, Thresholds, product_page};
pub use product_page::{Cell, Dot, Page, MAX_CANONICAL_PIXELS, MAX_IMAGE_PIXELS, MAX_POINTS};
use geometry::{Grid, Point, distance, numpy_sum};
use selection::{Comparison, Decision, Evidence};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

pub type Result<T> = runner::Result<T>;
pub const POLICY_ID: &str = "eb3d73cc5550144913cbb341fd2dcf82004003a18225f48963cf1a650f127e0c";
pub const MARGINS: [f64; 2] = [0.3, 0.05];

pub(super) fn error(message: &str) -> tract_onnx::prelude::TractError {
    tract_onnx::prelude::TractError::msg(message.to_string())
}

pub fn check_area(w: usize, h: usize, maximum: usize) -> Result<()> {
    Ok(product_page::check_area(w, h, maximum)?)
}

pub fn check_gray(img: &Gray) -> Result<()> {
    check_area(img.w, img.h, MAX_IMAGE_PIXELS)?;
    if img.data.len() != img.w * img.h {
        return Err(error("grayscale buffer length differs"));
    }
    Ok(())
}

/// Candidate file decoder, checking dimensions before allocating image pixels.
/// Mobile/browser wrappers can instead pass their oriented grayscale pixels.
#[cfg(feature = "image-io")]
pub fn open_gray(path: &Path) -> Result<Gray> {
    use image::{DynamicImage, ImageDecoder, ImageReader, Limits};
    let mut reader = ImageReader::open(path)?.with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(product_page::MAX_IMAGE_DIMENSION as u32);
    limits.max_image_height = Some(product_page::MAX_IMAGE_DIMENSION as u32);
    limits.max_alloc = Some((MAX_IMAGE_PIXELS * 4) as u64);
    reader.limits(limits);
    let mut decoder = reader.into_decoder()?;
    let (w, h) = decoder.dimensions();
    check_area(w as usize, h as usize, MAX_IMAGE_PIXELS)?;
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    let (w, h) = (image.width() as usize, image.height() as usize);
    Ok(match image {
        DynamicImage::ImageLuma8(g) => Gray {
            data: g.into_raw(),
            w,
            h,
        },
        other => Gray::from_rgb(other.to_rgb8().as_raw(), w, h),
    })
}

pub fn check_pitch(pitch: f64) -> Result<()> {
    Ok(product_page::check_pitch(pitch)?)
}

pub fn check_points(points: &[Point]) -> Result<()> {
    Ok(product_page::check_points(points)?)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sign {
    Positive,
    Negative,
}

impl Sign {
    pub fn factor(self) -> f64 {
        if self == Self::Positive { 1. } else { -1. }
    }
    pub fn opposite(self) -> Self {
        if self == Self::Positive {
            Self::Negative
        } else {
            Self::Positive
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arm {
    Selected,
    ExpandedSelected,
    Opposite,
    ExpandedOpposite,
    Original,
}

impl Arm {
    pub const ALL: [Self; 4] = [
        Self::Selected,
        Self::ExpandedSelected,
        Self::Opposite,
        Self::ExpandedOpposite,
    ];
    pub const CANDIDATES: [Self; 3] = [
        Self::ExpandedSelected,
        Self::Opposite,
        Self::ExpandedOpposite,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::Selected => "selected",
            Self::ExpandedSelected => "expanded_selected",
            Self::Opposite => "opposite",
            Self::ExpandedOpposite => "expanded_opposite",
            Self::Original => "original",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Frame {
    pub w: usize,
    pub h: usize,
    pub valid_w: usize,
    pub valid_h: usize,
    pub fx: f64,
    pub fy: f64,
    pub native_pitch: f64,
}

impl Frame {
    pub fn validate(&self) -> Result<()> {
        check_area(self.w, self.h, MAX_CANONICAL_PIXELS)?;
        check_pitch(self.native_pitch)?;
        if self.valid_w == 0
            || self.valid_h == 0
            || self.valid_w > self.w
            || self.valid_h > self.h
            || !self.fx.is_finite()
            || !self.fy.is_finite()
            || self.fx <= 0.
            || self.fy <= 0.
        {
            return Err(error("invalid canonical frame"));
        }
        Ok(())
    }
    pub fn forward(&self, p: Point) -> Point {
        [(p[0] + 0.5) * self.fx - 0.5, (p[1] + 0.5) * self.fy - 0.5]
    }
    pub fn back(&self, p: Point) -> Point {
        [(p[0] + 0.5) / self.fx - 0.5, (p[1] + 0.5) / self.fy - 0.5]
    }

    pub fn canonical(img: &Gray, pitch: f64) -> Result<(Self, Gray)> {
        check_gray(img)?;
        check_pitch(pitch)?;
        let f = 8. / pitch;
        let valid_w = (img.w as f64 * f).round_ties_even().max(1.) as usize;
        let valid_h = (img.h as f64 * f).round_ties_even().max(1.) as usize;
        check_area(valid_w, valid_h, MAX_CANONICAL_PIXELS)?;
        let frame = Self {
            w: valid_w.div_ceil(16) * 16,
            h: valid_h.div_ceil(16) * 16,
            valid_w,
            valid_h,
            fx: valid_w as f64 / img.w as f64,
            fy: valid_h as f64 / img.h as f64,
            native_pitch: pitch,
        };
        frame.validate()?;
        Ok((frame, preprocess::resize_lanczos(img, valid_w, valid_h)))
    }

    pub fn padded(&self, pixels: &Gray) -> Result<Canonical> {
        self.validate()?;
        check_gray(pixels)?;
        if (pixels.w, pixels.h) != (self.valid_w, self.valid_h) {
            return Err(error("view frame differs"));
        }
        let mut data = vec![0.; self.w * self.h];
        for y in 0..self.h {
            for x in 0..self.w {
                data[y * self.w + x] =
                    f32::from(pixels.data[y.min(pixels.h - 1) * pixels.w + x.min(pixels.w - 1)])
                        / 255.;
            }
        }
        Ok(Canonical {
            data,
            w: self.w,
            h: self.h,
            valid_w: self.valid_w,
            valid_h: self.valid_h,
            fx: self.fx,
            fy: self.fy,
        })
    }
}

pub fn validate_maps(maps: &OwnedMaps, frame: &Frame) -> Result<()> {
    frame.validate()?;
    if maps.c != 9
        || (maps.w, maps.h) != (frame.w, frame.h)
        || maps.data.len() != 9 * frame.w * frame.h
        || maps
            .data
            .iter()
            .any(|v| !v.is_finite() || !(0. ..=1.).contains(v))
    {
        return Err(error(
            "candidate requires finite nine-channel stride-one probabilities",
        ));
    }
    Ok(())
}

pub fn decode(maps: &OwnedMaps, frame: &Frame, centre: f32, filter: bool) -> Result<Page> {
    validate_maps(maps, frame)?;
    if !centre.is_finite() || !(0. ..=1.).contains(&centre) {
        return Err(error("invalid centre threshold"));
    }
    let native = braille_core::decode_page(
        &maps.view(),
        &DecodeParams {
            stride: 1,
            head: Head::Bits,
            thr: Thresholds {
                recto: 0.4,
                verso: 0.4,
                center: centre,
            },
            fx: frame.fx,
            fy: frame.fy,
            valid_w: frame.valid_w,
            valid_h: frame.valid_h,
            native_pitch: frame.native_pitch,
        },
    );
    let page = Page::from(native);
    page.validate()?;
    if filter { Ok(page.filtered()?) } else { Ok(page) }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Observation {
    pub points: Vec<Point>,
    pub native_pitch: f64,
    pub axis: Point,
    pub sign: Option<Sign>,
    pub observable: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Addition {
    pub point: Point,
    pub score: f64,
    pub channel: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Support {
    pub original_points: Vec<Point>,
    pub additions: Vec<Addition>,
    pub points: Vec<Point>,
    pub candidates: usize,
}

pub fn expand(original: &[Point], maps: &OwnedMaps, frame: &Frame) -> Result<Support> {
    check_points(original)?;
    validate_maps(maps, frame)?;
    let mut candidates = Vec::new();
    for channel in 0..2 {
        let heat = maps.view().channel(channel);
        let mut cand = vec![false; maps.w * maps.h];
        for y in 0..maps.h {
            for x in 0..maps.w {
                let v = heat[y * maps.w + x];
                if v < 0.1 {
                    continue;
                }
                cand[y * maps.w + x] = (y.saturating_sub(1)..(y + 2).min(maps.h)).all(|yy| {
                    (x.saturating_sub(1)..(x + 2).min(maps.w)).all(|xx| heat[yy * maps.w + xx] <= v)
                });
            }
        }
        for y in 0..maps.h {
            for x in 0..maps.w {
                if !cand[y * maps.w + x]
                    || (x > 0 && cand[y * maps.w + x - 1])
                    || (y > 0
                        && (x.saturating_sub(1)..(x + 2).min(maps.w))
                            .any(|xx| cand[(y - 1) * maps.w + xx]))
                {
                    continue;
                }
                let mut weights = Vec::new();
                let mut xs = Vec::new();
                let mut ys = Vec::new();
                for yy in y.saturating_sub(1)..(y + 2).min(maps.h) {
                    for xx in x.saturating_sub(1)..(x + 2).min(maps.w) {
                        let v = f64::from(heat[yy * maps.w + xx]);
                        weights.push(v);
                        xs.push(v * xx as f64);
                        ys.push(v * yy as f64);
                    }
                }
                let sum = numpy_sum(&weights);
                let p = [numpy_sum(&xs) / sum, numpy_sum(&ys) / sum];
                if p[0] >= frame.valid_w as f64 || p[1] >= frame.valid_h as f64 {
                    continue;
                }
                candidates.push(Addition {
                    point: frame.back(p),
                    score: f64::from(heat[y * maps.w + x]),
                    channel,
                });
            }
        }
    }
    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.point[1].total_cmp(&b.point[1]))
            .then(a.point[0].total_cmp(&b.point[0]))
            .then(a.channel.cmp(&b.channel))
    });
    let count = candidates.len();
    let radius = 0.5 * frame.native_pitch;
    let mut points = original.to_vec();
    let mut grid = Grid::new(&points, radius);
    let mut additions = Vec::new();
    for candidate in candidates {
        if grid
            .near(candidate.point, radius)
            .into_iter()
            .any(|i| distance(points[i], candidate.point) < radius)
        {
            continue;
        }
        if points.len() == MAX_POINTS {
            return Err(error("expanded support exceeds candidate limit"));
        }
        grid.push(candidate.point);
        points.push(candidate.point);
        additions.push(candidate);
    }
    Ok(Support {
        original_points: original.to_vec(),
        points,
        additions,
        candidates: count,
    })
}

pub fn render(
    pixels: &Gray,
    observation: &Observation,
    frame: &Frame,
    arm: Arm,
    support: Option<&Support>,
) -> Result<(Gray, normalize::Stats)> {
    frame.validate()?;
    check_gray(pixels)?;
    check_pitch(observation.native_pitch)?;
    check_points(&observation.points)?;
    if observation.native_pitch != frame.native_pitch
        || (pixels.w, pixels.h) != (frame.valid_w, frame.valid_h)
    {
        return Err(error("observation/view frame differs"));
    }
    let points = if matches!(arm, Arm::ExpandedSelected | Arm::ExpandedOpposite) {
        let support = support.ok_or_else(|| error("expanded support required"))?;
        if support.original_points != observation.points {
            return Err(error("original support differs"));
        }
        &support.points
    } else {
        &observation.points
    };
    check_points(points)?;
    if arm == Arm::Original || observation.sign.is_none() {
        return Ok((
            pixels.clone(),
            normalize::Stats {
                input_points: points.len(),
                ..Default::default()
            },
        ));
    }
    let mut sign = observation.sign.unwrap();
    if matches!(arm, Arm::Opposite | Arm::ExpandedOpposite) {
        sign = sign.opposite();
    }
    let bright = [
        observation.axis[0] * sign.factor() * frame.fx,
        observation.axis[1] * sign.factor() * frame.fy,
    ];
    let norm = (bright[0] * bright[0] + bright[1] * bright[1]).sqrt();
    let angle = normalize::rotation_angle([bright[0] / norm, bright[1] / norm], 1.)?;
    let points: Vec<_> = points.iter().map(|p| frame.forward(*p)).collect();
    normalize::normalize(
        pixels,
        &points,
        observation.native_pitch * (frame.fx + frame.fy) / 2.,
        angle,
    )
}

#[derive(Clone, Debug, Serialize)]
pub struct Forward {
    pub stage: String,
    pub frame: Frame,
    pub pixels_sha256: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ScaleScore {
    pub pitch: f64,
    pub count: usize,
    pub median: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct View {
    pub arm: Arm,
    pub pixels_sha256: String,
    pub page: Page,
    pub evidence: Evidence,
    pub normalization: normalize::Stats,
}

#[derive(Clone, Debug, Serialize)]
pub struct Recognition {
    pub policy: &'static str,
    pub model_sha256: [String; 2],
    pub page: Page,
    pub observation: Observation,
    pub frame: Frame,
    pub scale: Vec<ScaleScore>,
    pub producer_identity: Page,
    pub sign_scores: [f64; 2],
    pub prior: Option<Sign>,
    pub support: Support,
    pub views: Vec<View>,
    pub comparisons: [Comparison; 3],
    pub decision: Decision,
    pub forwards: Vec<Forward>,
}

pub fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Historical Python scale peaks use a float32 window sum but float64 weighted
/// offsets. The legacy native peak helper uses a double denominator instead;
/// retain the producer's actual arithmetic here, before choosing the scale rung.
pub fn scale_score(maps: &OwnedMaps) -> Result<(usize, Option<f64>)> {
    check_area(maps.w, maps.h, MAX_CANONICAL_PIXELS)?;
    if maps.c != 9 || maps.w < 3 || maps.h < 3 || maps.data.len() != 9 * maps.w * maps.h {
        return Err(error("invalid scale maps"));
    }
    if maps
        .data
        .iter()
        .any(|v| !v.is_finite() || !(0. ..=1.).contains(v))
    {
        return Err(error("invalid scale probabilities"));
    }
    let heat = maps.view().channel(0);
    let mut candidates = vec![false; maps.w * maps.h];
    for y in 0..maps.h {
        for x in 0..maps.w {
            let v = heat[y * maps.w + x];
            if v < 0.5 {
                continue;
            }
            candidates[y * maps.w + x] = (y.saturating_sub(1)..(y + 2).min(maps.h)).all(|yy| {
                (x.saturating_sub(1)..(x + 2).min(maps.w)).all(|xx| heat[yy * maps.w + xx] <= v)
            });
        }
    }
    let mut points = Vec::new();
    for y in 0..maps.h {
        for x in 0..maps.w {
            if !candidates[y * maps.w + x]
                || (x > 0 && candidates[y * maps.w + x - 1])
                || (y > 0
                    && (x.saturating_sub(1)..(x + 2).min(maps.w))
                        .any(|xx| candidates[(y - 1) * maps.w + xx]))
            {
                continue;
            }
            let mut weights = [0f32; 9];
            let mut xs = [0f64; 9];
            let mut ys = [0f64; 9];
            for dy in -1..=1isize {
                for dx in -1..=1isize {
                    let i = ((dy + 1) * 3 + dx + 1) as usize;
                    let (xx, yy) = (x as isize + dx, y as isize + dy);
                    if xx >= 0 && yy >= 0 && xx < maps.w as isize && yy < maps.h as isize {
                        weights[i] = heat[yy as usize * maps.w + xx as usize];
                    }
                    xs[i] = f64::from(weights[i]) * dx as f64;
                    ys[i] = f64::from(weights[i]) * dy as f64;
                }
            }
            let sum = ((weights[0] + weights[1]) + (weights[2] + weights[3]))
                + ((weights[4] + weights[5]) + (weights[6] + weights[7]))
                + weights[8];
            points.push([
                x as f64 + numpy_sum(&xs) / f64::from(sum),
                y as f64 + numpy_sum(&ys) / f64::from(sum),
            ]);
        }
    }
    if points.len() < 3 {
        return Ok((0, None));
    }
    check_points(&points)?;
    let grid = Grid::new(&points, 10.);
    let mut spacing = Vec::new();
    for (i, &p) in points.iter().enumerate() {
        let best = grid
            .near(p, 10.)
            .into_iter()
            .filter(|j| *j != i)
            .map(|j| distance(p, points[j]))
            .fold(f64::INFINITY, f64::min);
        if best > 6.4 && best < 10. {
            spacing.push(best);
        }
    }
    if spacing.is_empty() {
        Ok((0, None))
    } else {
        Ok((spacing.len(), Some(geometry::median(&mut spacing))))
    }
}

/// Owns both models and their bounded per-shape plan caches. One mutable owner
/// per recognition session; callbacks provide cancellation between expensive stages.
pub struct Product {
    producer: Model,
    reader: Model,
    model_sha256: [String; 2],
}

fn infer(
    model: &mut Model,
    pixels: &Gray,
    frame: &Frame,
    stage: &str,
    forwards: &mut Vec<Forward>,
    progress: &mut dyn FnMut(&str) -> Result<()>,
) -> Result<OwnedMaps> {
    progress(stage)?;
    let canonical = frame.padded(pixels)?;
    let maps = model.run(&canonical.data, canonical.h, canonical.w)?;
    validate_maps(&maps, frame)?;
    forwards.push(Forward {
        stage: stage.into(),
        frame: frame.clone(),
        pixels_sha256: hash(&pixels.data),
    });
    Ok(maps)
}

impl Product {
    pub fn from_bytes(producer: &[u8], reader: &[u8]) -> Result<Self> {
        let model_sha256 = [hash(producer), hash(reader)];
        let mut producer = Model::from_bytes(producer)?;
        let mut reader = Model::from_bytes(reader)?;
        if producer.multiple != 16 || reader.multiple != 16 {
            return Err(error("candidate input multiple must be 16"));
        }
        producer.set_plan_cache_limit(2);
        reader.set_plan_cache_limit(2);
        Ok(Self {
            producer,
            reader,
            model_sha256,
        })
    }

    pub fn open(producer: &Path, reader: &Path) -> Result<Self> {
        Self::from_bytes(&std::fs::read(producer)?, &std::fs::read(reader)?)
    }

    pub fn recognize(&mut self, img: &Gray) -> Result<Recognition> {
        self.recognize_with_progress(img, &mut |_| Ok(()))
    }

    pub fn recognize_with_progress(
        &mut self,
        img: &Gray,
        progress: &mut dyn FnMut(&str) -> Result<()>,
    ) -> Result<Recognition> {
        check_gray(img)?;
        let mut forwards = Vec::new();
        let mut scores = Vec::new();
        let long = img.w.max(img.h) as f64;
        let mut pitch = 8. * long / scale::CANON_LONG.0;
        while pitch >= 8. * long / scale::CANON_LONG.1 {
            let (frame, pixels) = Frame::canonical(img, pitch)?;
            let maps = infer(
                &mut self.producer,
                &pixels,
                &frame,
                &format!("producer/scale/{}", scores.len()),
                &mut forwards,
                progress,
            )?;
            let (count, median) = scale_score(&maps)?;
            scores.push(ScaleScore {
                pitch,
                count,
                median,
            });
            pitch /= scale::LADDER;
        }
        let mut best = &scores[0];
        for score in &scores[1..] {
            if score.count > best.count {
                best = score;
            }
        }
        let pitch = best
            .median
            .map_or(best.pitch, |median| best.pitch * median / 8.);
        let (frame, original) = Frame::canonical(img, pitch)?;
        let identity_maps = infer(
            &mut self.producer,
            &original,
            &frame,
            "producer/identity",
            &mut forwards,
            progress,
        )?;
        let producer_identity = decode(&identity_maps, &frame, 0.4, false)?;
        drop(identity_maps);
        let points: Vec<_> = producer_identity.dots.iter().map(|d| d.xy).collect();
        progress("producer/shading")?;
        let shading = shading::shading(img, &points, pitch)?;
        let mut sign_scores = [0.; 2];
        for (i, sign) in [Sign::Positive, Sign::Negative].into_iter().enumerate() {
            progress("producer/normalization")?;
            let angle = if shading.observable {
                normalize::rotation_angle(shading.axis, sign.factor())?
            } else {
                0.
            };
            let (relit, _) = normalize::normalize(img, &points, pitch, angle)?;
            let (_, canonical) = Frame::canonical(&relit, pitch)?;
            let maps = infer(
                &mut self.producer,
                &canonical,
                &frame,
                if i == 0 {
                    "producer/positive"
                } else {
                    "producer/negative"
                },
                &mut forwards,
                progress,
            )?;
            let page = decode(&maps, &frame, 0.4, false)?;
            sign_scores[i] =
                shading::confidence(&page.cells.iter().map(|c| c.score).collect::<Vec<_>>())?;
        }
        let sign = if !shading.observable {
            None
        } else if sign_scores[0] == sign_scores[1] {
            shading.prior
        } else if sign_scores[0] > sign_scores[1] {
            Some(Sign::Positive)
        } else {
            Some(Sign::Negative)
        };
        let observation = Observation {
            points,
            native_pitch: pitch,
            axis: shading.axis,
            sign,
            observable: shading.observable,
        };
        let original_maps = infer(
            &mut self.reader,
            &original,
            &frame,
            "reader/original",
            &mut forwards,
            progress,
        )?;
        let support = expand(&observation.points, &original_maps, &frame)?;
        // Keep only the original maps and the most recent candidate maps/pages.
        // Identity pixel aliases reuse original maps; candidate aliases reuse page/evidence.
        let mut views: Vec<View> = Vec::new();
        let original_hash = hash(&original.data);
        for arm in Arm::ALL {
            progress("reader/normalization")?;
            let (pixels, stats) = render(&original, &observation, &frame, arm, Some(&support))?;
            let pixels_hash = hash(&pixels.data);
            if let Some(previous) = views.iter().find(|v| v.pixels_sha256 == pixels_hash) {
                views.push(View {
                    arm,
                    normalization: stats,
                    ..previous.clone()
                });
                continue;
            }
            let page = if pixels_hash == original_hash {
                decode(&original_maps, &frame, 0.35, true)?
            } else {
                let maps = infer(
                    &mut self.reader,
                    &pixels,
                    &frame,
                    &format!("reader/{}", arm.name()),
                    &mut forwards,
                    progress,
                )?;
                decode(&maps, &frame, 0.35, true)?
            };
            let evidence = selection::evidence(&page, &pixels, &frame)?;
            views.push(View {
                arm,
                pixels_sha256: pixels_hash,
                page,
                evidence,
                normalization: stats,
            });
        }
        let comparisons: [Comparison; 3] = (1..4)
            .map(|i| {
                selection::compare(
                    &views[0].evidence,
                    &views[i].evidence,
                    pitch,
                    views[0].pixels_sha256 == views[i].pixels_sha256,
                    sign.is_some(),
                )
            })
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| error("missing recovery view"))?;
        let decision = selection::decide(&comparisons, MARGINS)?;
        let page = views
            .iter()
            .find(|v| v.arm == decision.arm)
            .unwrap()
            .page
            .clone();
        Ok(Recognition {
            policy: POLICY_ID,
            model_sha256: self.model_sha256.clone(),
            page,
            observation,
            frame,
            scale: scores,
            producer_identity,
            sign_scores,
            prior: shading.prior,
            support,
            views,
            comparisons,
            decision,
            forwards,
        })
    }
}
