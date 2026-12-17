#ifndef DEBRAILLER_FFI_H
#define DEBRAILLER_FFI_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { DB_OK = 0, DB_INVALID_INPUT = 1, DB_DECODE_ERROR = 3, DB_INTERNAL_ERROR = 5 };
// text is owned UTF-8: the decoded page as JSON on success, a message on error.
typedef struct { int32_t status; char *text; } DBResult;
// Source bounds are shared with Swift import and the native image decoder.
int32_t db_valid_source_size(size_t width, size_t height);
// Check that settings compiled into the Rust map decoder match the app's UTF-8 JSON.
int32_t db_printed_settings_match(const char *settings_json);
// Nine contiguous planes of sigmoid probabilities; each plane is ceil(canonical_height/4) x ceil(canonical_width/4).
// Input is unpadded. Results are expressed in the oriented source image's pixel coordinates.
DBResult db_decode_hybrid(const float *maps, size_t count, size_t canonical_width, size_t canonical_height,
                          size_t source_width, size_t source_height, double native_pitch);
DBResult db_decode_printed_base(const float *maps, size_t count, size_t canonical_width, size_t canonical_height,
                                size_t source_width, size_t source_height, double native_pitch);
double db_link_printed_rows(const double *xy, size_t n, int32_t *rows, int32_t *slots);

enum { DB_SIDE_UNKNOWN = 0, DB_SIDE_SINGLE = 1, DB_SIDE_DOUBLE = 2 };
enum { DB_TILE_RGB_SIZE = 1024, DB_MAP_STRIDE = 4, DB_MAP_HEADS = 9,
       DB_TILE_MAP_SIZE = DB_TILE_RGB_SIZE / DB_MAP_STRIDE };
// Synchronous tile provider. RGB input is packed 1024x1024x3. Output is 9x256x256 contiguous floats.
// Fill every output entry with a finite probability in [0, 1] before returning zero.
// Any other return value stops the reader immediately on cancellation or prediction failure.
typedef int32_t (*DBTileProvider)(void *context, const uint8_t *rgb, float *probabilities);
typedef void (*DBReadProgress)(void *context, double fraction);
// The image is upright RGBA. side is 0 (unknown), 1 (single) or 2 (double).
DBResult db_read_printed(const uint8_t *rgba, size_t count, int32_t width, int32_t height, int32_t side,
                         int32_t full_sheet, const char *settings_json, DBTileProvider predict, DBReadProgress progress, void *context);
// -1 compares the supplied view with a half-turn when orientation is uncertain.
// 0..3 force clockwise quarter turns. Cell and dot coordinates always refer to the
// input raster. The original db_read_printed entry point is equivalent to 0.
enum { DB_ORIENTATION_AUTO = -1 };
DBResult db_read_printed_oriented(const uint8_t *rgba, size_t count, int32_t width, int32_t height,
                                  int32_t side, int32_t full_sheet, int32_t orientation,
                                  const char *settings_json, DBTileProvider predict,
                                  DBReadProgress progress, void *context);
void db_printed_text_free(char *text);
// Release each returned text exactly once after copying it (NULL is allowed).
void db_text_free(char *text);
#ifdef __cplusplus
}
#endif
#endif
