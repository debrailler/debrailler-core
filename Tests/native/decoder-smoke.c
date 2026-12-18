// SPDX-License-Identifier: AGPL-3.0-only
// Compile against the packaged static decoder. No model or image is needed.
#include "braille_ffi.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    if (!db_valid_source_size(96, 80) || db_valid_source_size(0, 0) ||
        db_printed_settings_match("{}") || !isnan(db_link_printed_rows(NULL, 0, NULL, NULL)))
        return 1;

    DBResult invalid = db_decode_printed_base(NULL, 0, 48, 40, 96, 80, 8.0);
    db_text_free(invalid.text);
    if (invalid.status != DB_INVALID_INPUT)
        return 2;

    // Synthetic planes from the braille-ffi bridge test. Expect one Unicode cell.
    float maps[9][10][12] = {0};
    maps[0][3][4] = maps[1][3][6] = 1.0f;
    maps[2][3][5] = 0.8f;
    for (int y = 2; y <= 4; ++y)
        for (int x = 4; x <= 6; ++x)
            maps[3][y][x] = maps[7][y][x] = 1.0f;

    DBResult page = db_decode_hybrid(&maps[0][0][0], 9 * 10 * 12, 48, 40, 96, 80, 8.0);
    int ok = page.status == DB_OK && page.text && strstr(page.text, "\"lines\":[\"⠑\"]");
    if (page.text)
        puts(page.text);
    db_text_free(page.text);
    return ok ? 0 : 3;
}
