#pragma once
#include "braille_ffi.h"
#include <opencv2/core.hpp>
#include <cmath>
#include <stdexcept>
#include <string>

namespace printed {
// Immutable per read. Swift passes the same reader-settings.json used by desktop.
// Read the numbers once, outside the per-cell and per-pixel loops.
struct Document {
    struct Section {
        cv::FileNode node;
        double number(const char *key) const {
            auto value = node[key];
            if ((!value.isInt() && !value.isReal()) || !std::isfinite(double(value)) || double(value) <= 0)
                throw std::invalid_argument(std::string("Invalid document setting: ") + key);
            return double(value);
        }
        int count(const char *key) const {
            if (!node[key].isInt() || number(key) > 32766)
                throw std::invalid_argument(std::string("Invalid document count: ") + key);
            return int(node[key]);
        }
    };
#define DB_NUMBER(key) double key = number(#key)
#define DB_COUNT(key) int key = count(#key)
    struct Geometry : Section {
        DB_NUMBER(nominal_cell_period);
        DB_NUMBER(min_cell_period);
        DB_NUMBER(max_cell_period);
        DB_NUMBER(nominal_row_period);
        DB_NUMBER(min_row_period);
        DB_NUMBER(max_row_period);
        DB_NUMBER(max_local_deformation);
        DB_NUMBER(adjacent_period);
        DB_NUMBER(max_pair_dy);
    } geometry;
    struct Reader : Section {
        DB_COUNT(max_edge_px);
        DB_COUNT(tile_overlap_px);
        DB_NUMBER(dot_floor);
        DB_NUMBER(center_floor);
        DB_NUMBER(sparse_retry_floor);
        DB_COUNT(sparse_max_cells);
        DB_NUMBER(short_line_score);
        DB_COUNT(short_line_cells);
        DB_COUNT(spaced_min_gaps);
        DB_NUMBER(spaced_fraction);
    } reader;
    struct Probe : Section {
        DB_COUNT(max_edge_px);
        DB_NUMBER(blur_px);
        DB_NUMBER(blur_pitch);
        DB_NUMBER(contrast_clip);
        DB_NUMBER(energy_pitch);
        DB_COUNT(region_rows);
        DB_COUNT(region_columns);
        DB_NUMBER(dot_floor);
        DB_NUMBER(min_distance);
        DB_NUMBER(max_distance);
        DB_NUMBER(center_floor);
        DB_COUNT(patch_sites);
        DB_COUNT(patch_centers);
        DB_NUMBER(min_score);
        DB_NUMBER(min_gain);
        // Shared desktop patch-orientation diagnostics. The printed policy picks
        // orientation later from the full page and uses only the patch scale.
        DB_COUNT(flip_centers);
        DB_NUMBER(single_ratio);
        DB_NUMBER(unknown_ratio);
        DB_NUMBER(flip_quality);
        DB_COUNT(page_centers);
        DB_COUNT(page_sites);
        DB_NUMBER(page_quality);
        DB_NUMBER(page_gain);
        DB_COUNT(sparse_centers);
        DB_COUNT(texture_stride_px);
        DB_COUNT(texture_levels);
    } probe;
    struct Binding : Section {
        DB_COUNT(strips);
        DB_COUNT(min_pairs);
        DB_COUNT(min_populated_strips);
        DB_NUMBER(max_expansion);
    } binding;
    struct Fusion : Section {
        DB_NUMBER(small_scale);
        DB_NUMBER(medium_scale);
        DB_NUMBER(large_scale);
        DB_COUNT(heat_power);
        DB_COUNT(bit_power);
        DB_NUMBER(center_floor);
        DB_NUMBER(match_distance);
        DB_COUNT(max_bit_errors);
        DB_NUMBER(support_quality);
        DB_NUMBER(mass_floor);
        DB_NUMBER(unsupported_penalty);
        DB_NUMBER(min_score);
        DB_NUMBER(gain_ratio);
    } fusion;
    struct Relief : Section {
        DB_NUMBER(dot_floor);
        DB_COUNT(min_sites);
        DB_COUNT(min_vectors);
        DB_NUMBER(blur_pitch);
        DB_NUMBER(offset_pitch);
        DB_NUMBER(contrast_floor);
        DB_NUMBER(contrast_quantile);
        DB_NUMBER(derivative_blur);
        DB_NUMBER(peak_radius);
        DB_NUMBER(derivative_floor);
        DB_NUMBER(background_blur);
        DB_NUMBER(rotation_radius);
        DB_NUMBER(feather);
        DB_NUMBER(center_floor);
        DB_NUMBER(mixed_minority);
        DB_NUMBER(oblique_max_y);
        DB_NUMBER(mixed_coherence);
        DB_COUNT(oblique_sites);
        DB_COUNT(min_patterns);
        DB_NUMBER(handedness_gain);
        DB_NUMBER(reflect_coherence);
        DB_COUNT(adaptive_sites);
        DB_NUMBER(single_minority);
        DB_NUMBER(single_coherence);
        DB_COUNT(dense_sites);
        DB_NUMBER(dense_bias);
        DB_NUMBER(registration_min_x);
        DB_COUNT(registration_sites);
        DB_COUNT(reflect_centers);
        DB_NUMBER(below_minority);
        DB_NUMBER(below_coherence);
        DB_NUMBER(below_coverage);
        DB_NUMBER(below_quality);
        DB_NUMBER(match_radius);
        DB_NUMBER(match_fraction);
        DB_NUMBER(reflect_coverage);
        DB_NUMBER(reflect_gain);
    } relief;
    struct Radial : Section {
        DB_COUNT(min_vectors);
        DB_NUMBER(max_resultant);
        DB_NUMBER(min_alignment);
        DB_NUMBER(min_gain);
        DB_NUMBER(blend_band);
    } radial;
    struct Verification : Section {
        DB_NUMBER(center_floor);
        DB_COUNT(min_centers);
        DB_NUMBER(dot_floor);
        DB_COUNT(min_sites);
        DB_NUMBER(match_distance);
        DB_NUMBER(separation);
        DB_NUMBER(sample_offset);
        DB_NUMBER(noise_floor);
        DB_NUMBER(median_fraction);
        DB_NUMBER(veto_fraction);
        DB_NUMBER(center_decay);
        DB_NUMBER(negative_ceiling);
        DB_NUMBER(positive_floor);
        DB_NUMBER(negative_decay);
        DB_NUMBER(positive_decay);
    } verification;
    struct Registration : Section {
        DB_COUNT(min_cells);
        DB_COUNT(max_cells);
        DB_NUMBER(min_pitch_px);
        DB_NUMBER(max_pitch_px);
        DB_NUMBER(dot_floor);
        DB_NUMBER(strong_floor);
        DB_COUNT(min_face_sites);
        DB_NUMBER(polarity_floor);
        DB_COUNT(margin_slots);
        DB_COUNT(max_slots);
        DB_COUNT(min_fit_slots);
        DB_NUMBER(support_radius);
        DB_NUMBER(front_support);
        DB_NUMBER(back_support);
        DB_NUMBER(back_gain);
        DB_COUNT(back_search_sites);
        DB_NUMBER(back_radius);
        DB_NUMBER(front_radius);
        DB_NUMBER(example_floor);
        DB_COUNT(min_examples);
        DB_COUNT(max_examples);
        DB_NUMBER(profile_radius);
        DB_NUMBER(detail_blur);
        DB_NUMBER(peak_radius);
        DB_NUMBER(peak_penalty);
        DB_NUMBER(center_radius);
        DB_NUMBER(center_penalty);
        DB_NUMBER(overlap_sigma);
        DB_NUMBER(optical_floor);
        DB_NUMBER(overlap_cost);
        DB_NUMBER(optical_range);
        DB_NUMBER(vote_sigma);
        DB_NUMBER(vote_strength);
        DB_NUMBER(separation_offset);
        DB_NUMBER(separation_range);
        DB_NUMBER(sign_bias);
        DB_NUMBER(sign_range);
        DB_NUMBER(separation_weight);
        DB_NUMBER(polarity_weight);
        DB_NUMBER(geometry_gain);
        DB_NUMBER(geometry_weight);
        DB_NUMBER(known_radius);
        DB_NUMBER(bits_radius);
        DB_NUMBER(old_weight);
    } registration;
    struct Acceptance : Section {
        DB_NUMBER(anchor_support);
        DB_NUMBER(anchor_peak);
        DB_NUMBER(anchor_center);
        DB_COUNT(long_row_anchors);
        DB_NUMBER(short_row_peak);
        DB_NUMBER(known_support);
        DB_NUMBER(fused_center);
        DB_NUMBER(neighbor_peak);
        DB_NUMBER(fused_support);
        DB_NUMBER(known_confidence);
        DB_COUNT(neighbor_slots);
        DB_COUNT(raw_slots);
        DB_NUMBER(raw_center);
        DB_NUMBER(min_retained);
        DB_NUMBER(lost_distance);
        DB_NUMBER(confirmed_distance);
        DB_NUMBER(confirmed_polarity);
        DB_NUMBER(confirmed_fraction);
        DB_NUMBER(confirmed_score);
        DB_NUMBER(max_slot_error);
    } acceptance;
    struct Lattice : Section {
        DB_NUMBER(anchor);
        DB_NUMBER(high);
        DB_NUMBER(off_grid);
        DB_COUNT(min_anchors);
        DB_COUNT(period_samples);
        DB_NUMBER(period_sigma);
        DB_NUMBER(coherence_weight);
        DB_NUMBER(min_gap_ratio);
        DB_NUMBER(pair_radius);
        DB_NUMBER(min_dx);
        DB_NUMBER(skew_heights);
        DB_NUMBER(box_width);
        DB_NUMBER(box_height);
        DB_NUMBER(inlier_radius);
        DB_NUMBER(duplicate_radius);
        DB_NUMBER(snap_radius);
        DB_NUMBER(bit_floor);
        DB_NUMBER(dot_floor);
        DB_NUMBER(weak_center);
    } lattice;
    struct Sparse : Section {
        DB_NUMBER(min_step);
        DB_NUMBER(max_step);
        DB_NUMBER(max_dy);
        DB_COUNT(min_steps);
        DB_COUNT(fit_samples);
        DB_NUMBER(inlier_radius);
        DB_NUMBER(min_fraction);
        DB_NUMBER(recto_ratio);
        DB_NUMBER(dot_floor);
        DB_COUNT(min_dots);
        DB_NUMBER(owner_radius);
        DB_NUMBER(min_scale);
        DB_NUMBER(max_scale);
        DB_NUMBER(vacancy_radius);
        DB_NUMBER(match_radius);
        DB_NUMBER(peak_floor);
        DB_NUMBER(bit_floor);
        DB_COUNT(max_duplicate_cells);
        DB_NUMBER(duplicate_radius);
        DB_NUMBER(score_margin);
        DB_NUMBER(space_ratio);
    } sparse;
    struct Dedup : Section {
        DB_NUMBER(min_pitch_px);
        DB_NUMBER(max_pitch_px);
        DB_NUMBER(recto_ratio);
        DB_NUMBER(dot_floor);
        DB_COUNT(min_dots);
        DB_NUMBER(pair_distance);
        DB_NUMBER(subset_distance);
        DB_NUMBER(dot_distance);
        DB_NUMBER(max_dy);
        DB_NUMBER(phase_margin);
    } dedup;
    struct Phase : Section {
        DB_NUMBER(min_gap);
        DB_NUMBER(max_gap);
        DB_NUMBER(max_dy);
        DB_COUNT(min_gaps);
        DB_COUNT(page_anchors);
        DB_COUNT(row_anchors);
        DB_NUMBER(page_coherence);
        DB_NUMBER(row_coherence);
        DB_NUMBER(grid_coherence);
        DB_NUMBER(anomaly_coherence);
        DB_NUMBER(short_gap);
        DB_NUMBER(gap_error);
        DB_NUMBER(phase_error);
        DB_NUMBER(flip_penalty);
        DB_NUMBER(grid_weight);
        DB_NUMBER(overlap_gap);
        DB_NUMBER(overlap_penalty);
        DB_NUMBER(overlap_weight);
        DB_COUNT(full_weight_slots);
        DB_NUMBER(wide_weight);
        DB_NUMBER(transition_weight);
        DB_NUMBER(min_gain);
    } phase;
#undef DB_COUNT
#undef DB_NUMBER
    explicit Document(const cv::FileNode &doc)
        : geometry{{doc["geometry"]}}, reader{{doc["reader"]}}, probe{{doc["probe"]}},
          binding{{doc["binding"]}}, fusion{{doc["fusion"]}}, relief{{doc["relief"]}},
          radial{{doc["radial"]}}, verification{{doc["verification"]}}, registration{{doc["registration"]}},
          acceptance{{doc["acceptance"]}}, lattice{{doc["lattice"]}}, sparse{{doc["sparse"]}},
          dedup{{doc["dedup"]}}, phase{{doc["phase"]}} {
        if (reader.tile_overlap_px >= DB_TILE_RGB_SIZE || reader.tile_overlap_px % DB_MAP_STRIDE ||
            reader.max_edge_px < 9 || reader.max_edge_px > 4096 ||
            probe.region_rows * probe.region_columns > 128 || binding.strips < binding.min_populated_strips ||
            binding.min_populated_strips < 2 || binding.max_expansion < 1 || binding.max_expansion > 4 ||
            relief.offset_pitch > 1 || relief.contrast_quantile > 1 || radial.blend_band > 1 ||
            geometry.max_local_deformation >= 1 || geometry.min_cell_period > geometry.nominal_cell_period ||
            geometry.nominal_cell_period > geometry.max_cell_period || phase.min_gap >= phase.max_gap ||
            geometry.min_row_period > geometry.nominal_row_period ||
            geometry.nominal_row_period > geometry.max_row_period ||
            reader.sparse_retry_floor < reader.center_floor || reader.sparse_retry_floor > 1 ||
            reader.dot_floor > 1 || reader.short_line_score > 1 || reader.spaced_fraction > 1 ||
            probe.min_distance >= probe.max_distance || probe.single_ratio < 1 ||
            probe.single_ratio > probe.unknown_ratio || fusion.small_scale >= fusion.medium_scale ||
            fusion.medium_scale >= 1 || fusion.large_scale <= 1 || fusion.max_bit_errors > 6 ||
            fusion.gain_ratio < 1 || fusion.heat_power != 3 || fusion.bit_power != 2 ||
            relief.feather > relief.rotation_radius || relief.mixed_minority >= .5 ||
            relief.single_minority >= .5 || relief.below_minority >= .5 || relief.dense_bias >= .5 ||
            radial.max_resultant > 1 || radial.min_alignment > 1 || radial.min_gain > 1 ||
            dedup.min_pitch_px >= dedup.max_pitch_px || dedup.subset_distance > dedup.pair_distance ||
            phase.overlap_gap > phase.short_gap || phase.page_coherence > phase.grid_coherence ||
            phase.gap_error >= .5 || registration.support_radius >= .5)
            throw std::invalid_argument("Invalid printed scale, geometry or fusion settings.");
        const auto &r = registration;
        const auto &v = verification;
        if (v.positive_floor >= v.negative_ceiling || v.negative_ceiling > 1 || v.center_decay > 1 ||
            v.positive_decay > 1 || v.negative_decay > 1 || v.veto_fraction > 1 ||
            r.min_cells > r.max_cells || r.max_cells > r.max_slots || r.min_pitch_px >= r.max_pitch_px ||
            r.min_examples > r.max_examples || r.dot_floor > r.strong_floor ||
            r.strong_floor > r.example_floor || r.min_pitch_px * r.profile_radius <= .5 ||
            r.profile_radius > 1 || r.max_pitch_px > reader.max_edge_px || r.known_radius > r.bits_radius ||
            r.geometry_weight > 1 || r.old_weight > 1 || r.separation_weight > 1 || r.polarity_weight > 1 ||
            acceptance.min_retained > 1 || lattice.weak_center < .12 || lattice.weak_center > .18 ||
            lattice.weak_center >= lattice.high || lattice.high > lattice.anchor ||
            lattice.anchor > lattice.off_grid || lattice.off_grid > 1 || lattice.period_samples < 2 ||
            sparse.min_step >= sparse.max_step || sparse.min_scale > 1 || sparse.max_scale < 1 ||
            sparse.bit_floor > sparse.peak_floor || sparse.match_radius > 1 || sparse.peak_floor > 1)
            throw std::invalid_argument("Invalid printed evidence, lattice or spacing settings.");
    }
};
} // namespace printed
