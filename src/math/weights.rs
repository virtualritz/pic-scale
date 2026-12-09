/*
 * Copyright (c) Radzivon Bartoshyk. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1.  Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2.  Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3.  Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use crate::filter_weights::{FilterBounds, FilterWeights};
use crate::math::bilinear::bilinear;
use crate::math::gaussian::Exponential;
use crate::math::kaiser::BesselI0;
use crate::math::sinc::{Sinc, Trigonometry};
use crate::math::{ConstPI, ConstSqrt2, Jinc};
use crate::sampler::ResamplingFilter;
use crate::validation::try_vec;
use crate::{MinificationKernel, PicScaleError, ResamplingFunction};
use num_traits::{AsPrimitive, Float, MulAdd, Signed};
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub};

pub(crate) trait WeightsGenerator<R> {
    fn make_weights(
        function: ResamplingFunction,
        minification: Option<MinificationKernel>,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<R>, PicScaleError>;
}

impl WeightsGenerator<f32> for u8 {
    fn make_weights(
        function: ResamplingFunction,
        minification: Option<MinificationKernel>,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, minification, in_size, out_size)
    }
}

impl WeightsGenerator<f32> for u16 {
    fn make_weights(
        function: ResamplingFunction,
        minification: Option<MinificationKernel>,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, minification, in_size, out_size)
    }
}

impl WeightsGenerator<f32> for i16 {
    fn make_weights(
        function: ResamplingFunction,
        minification: Option<MinificationKernel>,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, minification, in_size, out_size)
    }
}

impl WeightsGenerator<f32> for f32 {
    fn make_weights(
        function: ResamplingFunction,
        minification: Option<MinificationKernel>,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, minification, in_size, out_size)
    }
}

impl WeightsGenerator<f64> for f32 {
    fn make_weights(
        function: ResamplingFunction,
        minification: Option<MinificationKernel>,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f64>, PicScaleError> {
        generate_weights::<f64, DoubleDouble>(function, minification, in_size, out_size)
    }
}

use crate::math::dd::DoubleDouble;
#[cfg(feature = "nightly_f16")]
use core::f16;

#[cfg(feature = "nightly_f16")]
impl WeightsGenerator<f32> for f16 {
    fn make_weights(
        function: ResamplingFunction,
        minification: Option<MinificationKernel>,
        in_size: usize,
        out_size: usize,
    ) -> Result<FilterWeights<f32>, PicScaleError> {
        generate_weights::<f32, f64>(function, minification, in_size, out_size)
    }
}

fn generate_weights<
    T,
    W: AddAssign
        + Mul<W, Output = W>
        + Add<W, Output = W>
        + Sub<W, Output = W>
        + Div<W, Output = W>
        + 'static
        + Copy
        + Clone
        + AsPrimitive<T>
        + AsPrimitive<f32>
        + PartialOrd
        + PartialEq,
>(
    function: ResamplingFunction,
    minification: Option<MinificationKernel>,
    in_size: usize,
    out_size: usize,
) -> Result<FilterWeights<T>, PicScaleError>
where
    T: Copy
        + Neg
        + Signed
        + Float
        + 'static
        + ConstPI
        + MulAssign<T>
        + AddAssign<T>
        + AsPrimitive<f64>
        + AsPrimitive<usize>
        + Jinc<T>
        + ConstSqrt2
        + Default
        + AsPrimitive<i32>
        + Trigonometry
        + Exponential
        + Sinc
        + BesselI0
        + MulAdd<Output = T>
        + AsPrimitive<W>
        + AsPrimitive<f32>,
    f32: AsPrimitive<T> + AsPrimitive<W>,
    f64: AsPrimitive<T>,
    i64: AsPrimitive<T>,
    i32: AsPrimitive<T>,
    usize: AsPrimitive<T>,
{
    // The caller's kernel replaces the function only on an axis that minifies.
    let minification = minification.filter(|_| in_size > out_size);
    let resampling_filter = match minification {
        Some(custom) => ResamplingFilter::new_minification(bilinear, custom.support),
        None => function.get_resampling_filter(),
    };
    let scale = in_size.as_() / out_size.as_();
    let is_resizable_kernel = resampling_filter.is_resizable_kernel;
    let filter_scale_cutoff = match is_resizable_kernel {
        true => scale.max(1f32.as_()),
        false => 1f32.as_(),
    };
    let filter_base_size: T = (resampling_filter.min_kernel_size as f64 * 2f64).as_();
    let resampling_function = resampling_filter.kernel;

    let is_area = resampling_filter.is_area && scale < 1.as_();

    let mut bounds: Vec<FilterBounds> = try_vec![FilterBounds::new(0, 0); out_size];

    if !is_area {
        let window_func = resampling_filter.window;
        let base_size: usize = (filter_base_size * filter_scale_cutoff).round().as_();
        // A minification kernel gets its exact window: every source pixel
        // whose centre lies within the half-width, in source pixels, of the
        // destination pixel's centre. That is at most `floor(2 r) + 1` taps.
        let exact_radius: Option<T> = minification.map(|custom| {
            let support: T = custom.support.as_();
            support * filter_scale_cutoff
        });
        let kernel_size = match exact_radius {
            Some(radius) => {
                let taps: usize = (radius + radius).floor().as_();
                taps + 1
            }
            None => base_size,
        };
        let filter_radius = match exact_radius {
            Some(radius) => radius,
            None => base_size.as_() / 2.as_(),
        };
        let ones_t: T = 1f32.as_();
        let filter_scale = ones_t / filter_scale_cutoff;
        let mut weights: Vec<T> = try_vec![T::default(); kernel_size * out_size];
        let mut local_filters = try_vec![T::default(); kernel_size];
        let mut filter_position = 0usize;
        let blur_scale: T = match window_func {
            None => 1f32.as_(),
            Some(window) => {
                let window_blur_t: T = window.blur.as_();
                if window_blur_t > 0f32.as_() {
                    ones_t / window_blur_t
                } else {
                    0f32.as_()
                }
            }
        };
        for (i, bound) in bounds.iter_mut().enumerate() {
            let center_x = ((i.as_() + 0.5.as_()) * scale).min(in_size.as_());
            let mut weights_sum: W = 0f32.as_();
            let mut local_filter_iteration = 0usize;

            let center = center_x - 0.5.as_();

            let (start, end): (usize, usize) = match exact_radius {
                // Tap `k` has its centre at `k + 0.5`, so its distance from
                // the destination pixel's centre is `k - center`.
                Some(radius) => {
                    let start: usize = (center - radius).ceil().max(0f32.as_()).as_();
                    let last: T = (center + radius).floor() + 1f32.as_();
                    let end: usize = last
                        .min(start.as_() + kernel_size.as_())
                        .min(in_size.as_())
                        .as_();
                    (start, end)
                }
                None => {
                    let start: usize = (center_x - filter_radius).floor().max(0f32.as_()).as_();
                    let end: usize = (center_x + filter_radius)
                        .ceil()
                        .min(start.as_() + kernel_size.as_())
                        .min(in_size.as_())
                        .as_();
                    (start, end)
                }
            };

            for (k, filter) in (start..end).zip(local_filters.iter_mut()) {
                let dx = k.as_() - center;
                let weight;
                if let Some(resampling_window) = window_func {
                    let mut x = dx.abs();
                    let resampling_blur_t: T = resampling_window.blur.as_();
                    let resampling_taper_t: T = resampling_window.taper.as_();
                    x = if resampling_blur_t > 0f32.as_() {
                        x * blur_scale
                    } else {
                        x
                    };
                    x = if x <= resampling_taper_t {
                        0f32.as_()
                    } else {
                        (x - resampling_taper_t) / (ones_t - resampling_taper_t)
                    };
                    let window_producer = resampling_window.window;
                    let x_kernel_scaled = x * filter_scale;
                    let window = if x < resampling_window.window_size.as_() {
                        window_producer(x_kernel_scaled * resampling_window.window_size.as_())
                    } else {
                        0f32.as_()
                    };
                    weight = window * resampling_function(x_kernel_scaled);
                } else {
                    let dx = dx.abs();
                    weight = match minification {
                        Some(custom) => {
                            let distance: f32 = (dx * filter_scale).as_();
                            (custom.kernel)(distance).as_()
                        }
                        None => resampling_function(dx * filter_scale),
                    };
                }
                weights_sum += weight.as_();
                *filter = weight;
                local_filter_iteration += 1;
            }

            if resampling_filter.is_ewa && !local_filters.is_empty() {
                weights_sum = 0f32.as_();
                for (j, filter) in local_filters
                    .iter_mut()
                    .take(local_filter_iteration)
                    .enumerate()
                {
                    // recompute weight using 2D radial distance from center
                    // dx is the 1D offset we already computed per tap; treat it as the radial r
                    let tap_pos: T = (start + j).as_();
                    let dx = (tap_pos - center).abs();
                    // r² = dx² — in 1D separable EWA pass, r = |dx|, but we weight
                    // using jinc(r) * window(r) so it behaves as a slice through
                    // the 2D circular kernel rather than an outer product of 1D kernels
                    let r = dx * filter_scale;
                    let ewa_weight = if r < resampling_filter.min_kernel_size.as_() {
                        T::jinc(r)
                            * match window_func {
                                Some(w) => {
                                    let wr = r / resampling_filter.min_kernel_size.as_();
                                    (w.window)(wr * w.window_size.as_())
                                }
                                None => 1f32.as_(),
                            }
                    } else {
                        0f32.as_()
                    };
                    *filter = ewa_weight;
                    weights_sum += ewa_weight.as_();
                }
            }

            let size = end - start;

            *bound = FilterBounds::new(start, size);

            if weights_sum != 0f32.as_() {
                let ones_w: W = 1f32.as_();
                let recpeq = ones_w / weights_sum;

                for (dst, src) in weights
                    .iter_mut()
                    .skip(filter_position)
                    .take(size)
                    .zip(local_filters.iter().take(size))
                {
                    let src_w: W = src.as_();
                    *dst = (src_w * recpeq).as_();
                }
            }

            filter_position += kernel_size;
        }

        Ok(FilterWeights::<T>::new(
            weights,
            kernel_size,
            kernel_size,
            out_size,
            filter_radius.as_(),
            bounds,
        ))
    } else {
        // Simulating INTER_AREA from OpenCV, for up scaling here,
        // this is necessary because weight computation is different
        // from any other func
        let inv_scale: T = 1.as_() / scale;
        let kernel_size = 2;
        let filter_radius: T = 1.as_();
        let mut weights: Vec<T> = try_vec![T::default(); kernel_size * out_size];
        let mut local_filters = try_vec![T::default(); kernel_size];
        let mut filter_position = 0usize;

        for (i, bound) in bounds.iter_mut().enumerate() {
            let mut weights_sum: W = 0f32.as_();

            let sx: T = (i.as_() * scale).floor();
            let fx = (i as i64 + 1).as_() - (sx + 1.as_()) * inv_scale;
            let dx = if fx <= 0.as_() {
                0.as_()
            } else {
                fx - fx.floor()
            };
            let dx = dx.abs();
            let weight0 = 1.as_() - dx;
            let weight1: T = dx;
            local_filters[0] = weight0;
            local_filters[1] = weight1;

            let start: usize = sx.floor().max(0f32.as_()).as_();
            let end: usize = (sx + kernel_size.as_())
                .ceil()
                .min(start.as_() + kernel_size.as_())
                .min(in_size.as_())
                .as_();

            let size = end - start;

            weights_sum += weight0.as_();
            if size > 1 {
                weights_sum += weight1.as_();
            }
            *bound = FilterBounds::new(start, size);

            if weights_sum != 0f32.as_() {
                let ones_w: W = 1f32.as_();
                let recpeq = ones_w / weights_sum;

                for (dst, src) in weights
                    .iter_mut()
                    .skip(filter_position)
                    .take(size)
                    .zip(local_filters.iter().take(size))
                {
                    let src_w: W = src.as_();
                    *dst = (src_w * recpeq).as_();
                }
            } else {
                weights[filter_position] = 1.as_();
            }

            filter_position += kernel_size;
        }

        Ok(FilterWeights::new(
            weights,
            kernel_size,
            kernel_size,
            out_size,
            filter_radius.as_(),
            bounds,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::lanczos::lanczos2;

    fn weights(
        minification: Option<MinificationKernel>,
        in_size: usize,
        out_size: usize,
    ) -> FilterWeights<f32> {
        <f32 as WeightsGenerator<f32>>::make_weights(
            ResamplingFunction::Lanczos2,
            minification,
            in_size,
            out_size,
        )
        .unwrap()
    }

    /// The weights of a minification kernel are the kernel at the distance,
    /// in destination pixels, of every source pixel centre within the
    /// half-width, divided by their sum.
    #[test]
    fn minification_kernel_weights_cover_the_whole_support() {
        let kernel = MinificationKernel {
            kernel: lanczos2::<f32>,
            support: 2.0,
        };
        let (in_size, out_size) = (211usize, 89usize);
        let scale = in_size as f64 / out_size as f64;
        let actual = weights(Some(kernel), in_size, out_size);
        for (index, (bound, taps)) in actual
            .bounds
            .iter()
            .zip(actual.weights.chunks_exact(actual.kernel_size))
            .enumerate()
        {
            let center = (index as f64 + 0.5) * scale;
            let expected: Vec<(usize, f64)> = (0..in_size)
                .map(|tap| (tap, (tap as f64 + 0.5 - center) / scale))
                .filter(|&(_, distance)| distance.abs() < 2.0)
                .map(|(tap, distance)| (tap, lanczos2::<f64>(distance.abs())))
                .collect();
            let sum: f64 = expected.iter().map(|&(_, weight)| weight).sum();
            for &(tap, weight) in &expected {
                // A tap at the rim may fall out in `f32`: its weight is zero.
                let got = tap
                    .checked_sub(bound.start)
                    .filter(|&offset| offset < bound.size)
                    .map_or(0.0, |offset| f64::from(taps[offset]));
                assert!(
                    (got - weight / sum).abs() < 1e-5,
                    "destination {index}, tap {tap}: {got} for {}",
                    weight / sum
                );
            }
        }
    }

    /// The kernel sets the tap count on an axis that minifies, and each
    /// destination pixel's weights sum to one.
    #[test]
    fn minification_kernel_sets_the_support() {
        fn box_kernel(x: f32) -> f32 {
            if x < 5.0 { 1.0 } else { 0.0 }
        }
        let wide = MinificationKernel {
            kernel: box_kernel,
            support: 5.0,
        };
        let actual = weights(Some(wide), 600, 300);
        assert_eq!(actual.kernel_size, 21);
        actual
            .weights
            .chunks_exact(actual.kernel_size)
            .for_each(|taps| {
                let sum: f32 = taps.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "{sum}");
            });
    }

    /// An axis that magnifies or keeps its size ignores the kernel.
    #[test]
    fn minification_kernel_is_ignored_without_minification() {
        fn zero(_: f32) -> f32 {
            0.0
        }
        let unused = MinificationKernel {
            kernel: zero,
            support: 9.0,
        };
        for out_size in [298, 600] {
            let expected = weights(None, 298, out_size);
            let actual = weights(Some(unused), 298, out_size);
            assert_eq!(expected.kernel_size, actual.kernel_size);
            assert_eq!(expected.weights, actual.weights);
        }
    }
}
