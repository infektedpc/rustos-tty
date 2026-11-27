//! `rustos-tty`: terminal line discipline + VT escape handling over a
//! [`rustos_fb::Framebuffer`].
//!
//! The [`Terminal`] owns the framebuffer and a shadow cell buffer
//! (one [`Cell`] per text cell: the character plus its effective
//! colours). Bytes fed to it are interpreted as a terminal would:
//!
//! * printable ASCII prints at the cursor and advances it (wrapping
//!   and scrolling at the edges);
//! * `\n` / `\r` / backspace / tab behave as line discipline;
//! * CSI sequences are parsed by a small state machine and applied:
//!   SGR colours (`ESC[…m`, basic 8 + bright + reset), clear screen
//!   (`ESC[2J`, plus `0J`/`1J`), cursor position (`ESC[…H`/`f`),
//!   cursor moves (`ESC[…A/B/C/D`), erase line (`ESC[…K`).
//!   Unknown sequences (including private `ESC[?…` ones) are consumed
//!   and ignored, never printed and never stuck — the parser always
//!   returns to the ground state.
//! * non-ASCII bytes (>= `0x7F`, e.g. UTF-8 continuation bytes) draw
//!   a solid block, exactly like the VGA console's `0xFE`: this
//!   console is ASCII-only.
//!
//! The cursor is drawn as the inverted cell under it (swapped
//! foreground/background), erased by redrawing the cell from the
//! shadow buffer — so moving the cursor never leaves artifacts and
//! never erases text.
//!
//! The crate is `no_std` (with `alloc` for the shadow buffer) and
//! host-testable: the unit tests drive a `Terminal` over a small fake
//! framebuffer and assert cells, cursor, and pixels.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

use alloc::vec::Vec;
use core::fmt;
use rustos_fb::{Framebuffer, Rgb};

/// The 16 terminal colours (standard VGA palette values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Color {
    Black = 0,
    Red = 1,
    Green = 2,
    Yellow = 3,
    Blue = 4,
    Magenta = 5,
    Cyan = 6,
    White = 7,
    BrightBlack = 8,
    BrightRed = 9,
    BrightGreen = 10,
    BrightYellow = 11,
    BrightBlue = 12,
    BrightMagenta = 13,
    BrightCyan = 14,
    BrightWhite = 15,
}

impl Color {
    /// The colour as an RGB triple (standard VGA palette).
    pub const fn rgb(self) -> Rgb {
        match self {
            Color::Black => Rgb::new(0, 0, 0),
            Color::Red => Rgb::new(170, 0, 0),
            Color::Green => Rgb::new(0, 170, 0),
            Color::Yellow => Rgb::new(170, 85, 0),
            Color::Blue => Rgb::new(0, 0, 170),
            Color::Magenta => Rgb::new(170, 0, 170),
            Color::Cyan => Rgb::new(0, 170, 170),
            Color::White => Rgb::new(170, 170, 170),
            Color::BrightBlack => Rgb::new(85, 85, 85),
            Color::BrightRed => Rgb::new(255, 85, 85),
            Color::BrightGreen => Rgb::new(85, 255, 85),
            Color::BrightYellow => Rgb::new(255, 255, 85),
            Color::BrightBlue => Rgb::new(85, 85, 255),
            Color::BrightMagenta => Rgb::new(255, 85, 255),
            Color::BrightCyan => Rgb::new(85, 255, 255),
            Color::BrightWhite => Rgb::new(255, 255, 255),
        }
    }

    /// One of the 8 base colours (SGR 30–37 / 40–47).
    pub const fn from_base(n: u8) -> Color {
        match n {
            0 => Color::Black,
            1 => Color::Red,
            2 => Color::Green,
            3 => Color::Yellow,
            4 => Color::Blue,
            5 => Color::Magenta,
            6 => Color::Cyan,
            _ => Color::White,
        }
    }

    /// One of the 8 bright colours (SGR 90–97 / 100–107).
    pub const fn from_bright(n: u8) -> Color {
        match n {
            0 => Color::BrightBlack,
            1 => Color::BrightRed,
            2 => Color::BrightGreen,
            3 => Color::BrightYellow,
            4 => Color::BrightBlue,
            5 => Color::BrightMagenta,
            6 => Color::BrightCyan,
            _ => Color::BrightWhite,
        }
    }

    /// The bright variant of a base colour (SGR 1 bold); bright
    /// colours stay bright.
    pub const fn bright(self) -> Color {
        match self {
            Color::Black => Color::BrightBlack,
            Color::Red => Color::BrightRed,
            Color::Green => Color::BrightGreen,
            Color::Yellow => Color::BrightYellow,
            Color::Blue => Color::BrightBlue,
            Color::Magenta => Color::BrightMagenta,
            Color::Cyan => Color::BrightCyan,
            Color::White => Color::BrightWhite,
            other => other,
        }
    }
}

/// One text cell in the shadow buffer: the character plus the
/// *effective* colours it was drawn with (bold already applied, so
/// redrawing a cell never needs terminal state).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cell {
    pub ch: u8,
    pub fg: Color,
    pub bg: Color,
}

impl Cell {
    /// A blank cell in the given colours.
    pub const fn blank(fg: Color, bg: Color) -> Self {
        Self { ch: b' ', fg, bg }
    }
}

/// Escape-sequence parser state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseState {
    /// Ordinary bytes: printables, line discipline, `ESC` enters
    /// [`ParseState::Escape`].
    Normal,
    /// After `ESC`: `[` enters [`ParseState::Csi`], anything else
    /// is an ignored escape (back to `Normal`).
    Escape,
    /// Inside `ESC[`: digits/`;` build parameters, a final byte
    /// (`0x40`–`0x7E`) dispatches, anything else aborts to `Normal`.
    Csi,
}

/// Maximum CSI parameters collected (more are dropped, never a
/// panic: a hostile escape cannot overflow the parser).
const MAX_CSI_PARAMS: usize = 8;

/// A terminal over a framebuffer.
pub struct Terminal {
    fb: Framebuffer,
    cols: usize,
    rows: usize,
    /// Shadow buffer: `rows * cols` cells, row-major. The source of
    /// truth for what is on screen; the framebuffer is just pixels.
    cells: Vec<Cell>,
    cursor_col: usize,
    cursor_row: usize,
    /// Current SGR foreground/background (base colours; `bold`
    /// upgrades the foreground at draw time).
    fg: Color,
    bg: Color,
    bold: bool,
    /// Glyphs drawn since creation (diagnostic: the kernel logs it
    /// to serial as live proof the console renders).
    glyphs_drawn: u64,
    state: ParseState,
    csi_params: [u16; MAX_CSI_PARAMS],
    csi_count: usize,
    csi_current: u16,
    csi_has_digit: bool,
    csi_private: bool,
}

impl Terminal {
    /// Create a terminal over `fb`: clear the screen to black,
    /// cursor home, cursor drawn.
    pub fn new(mut fb: Framebuffer) -> Self {
        let cols = fb.cols();
        let rows = fb.rows();
        fb.fill(Rgb::BLACK);
        let mut term = Self {
            fb,
            cols,
            rows,
            cells: alloc::vec![Cell::blank(Color::White, Color::Black); cols * rows],
            cursor_col: 0,
            cursor_row: 0,
            fg: Color::White,
            bg: Color::Black,
            bold: false,
            glyphs_drawn: 0,
            state: ParseState::Normal,
            csi_params: [0; MAX_CSI_PARAMS],
            csi_count: 0,
            csi_current: 0,
            csi_has_digit: false,
            csi_private: false,
        };
        term.draw_cursor();
        term
    }

    /// Text columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Text rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Cursor position as (row, col), 0-based.
    pub fn cursor(&self) -> (usize, usize) {
        (self.cursor_row, self.cursor_col)
    }

    /// Glyphs drawn since creation.
    pub fn glyphs_drawn(&self) -> u64 {
        self.glyphs_drawn
    }

    /// FNV-1a checksum of the pixel buffer (see
    /// [`Framebuffer::checksum`]).
    pub fn checksum(&self) -> u64 {
        self.fb.checksum()
    }

    /// Pixels that differ from black — how much text/cursor is
    /// actually drawn (see [`Framebuffer::non_background_pixels`]).
    pub fn lit_pixels(&self) -> u64 {
        self.fb.non_background_pixels(Rgb::BLACK)
    }

    /// Framebuffer width in pixels.
    pub fn fb_width(&self) -> usize {
        self.fb.width()
    }

    /// Framebuffer height in pixels.
    pub fn fb_height(&self) -> usize {
        self.fb.height()
    }

    /// Framebuffer stride in pixels.
    pub fn fb_stride(&self) -> usize {
        self.fb.stride()
    }

    /// Read back one shadow cell (`None` out of range). Tests and
    /// diagnostics; the kernel never needs it.
    pub fn cell_at(&self, row: usize, col: usize) -> Option<Cell> {
        if row >= self.rows || col >= self.cols {
            return None;
        }
        Some(self.cells[row * self.cols + col])
    }

    /// Feed one byte through the parser.
    pub fn write_byte(&mut self, b: u8) {
        match self.state {
            ParseState::Normal => match b {
                0x1B => self.state = ParseState::Escape,
                b'\n' => self.newline(),
                b'\r' => {
                    self.erase_cursor();
                    self.cursor_col = 0;
                    self.draw_cursor();
                }
                0x08 => {
                    self.erase_cursor();
                    self.cursor_col = self.cursor_col.saturating_sub(1);
                    self.draw_cursor();
                }
                b'\t' => {
                    self.erase_cursor();
                    let next = (self.cursor_col / 8 + 1) * 8;
                    self.cursor_col = next.min(self.cols.saturating_sub(1));
                    self.draw_cursor();
                }
                0x20..=0x7E => self.put_char(b),
                0x7F.. => self.put_char(0xFF), // non-ASCII: block
                _ => {} // other control bytes: ignored
            },
            ParseState::Escape => match b {
                b'[' => {
                    self.state = ParseState::Csi;
                    self.csi_params = [0; MAX_CSI_PARAMS];
                    self.csi_count = 0;
                    self.csi_current = 0;
                    self.csi_has_digit = false;
                    self.csi_private = false;
                }
                _ => self.state = ParseState::Normal,
            },
            ParseState::Csi => match b {
                b'0'..=b'9' => {
                    self.csi_current = self
                        .csi_current
                        .saturating_mul(10)
                        .saturating_add((b - b'0') as u16)
                        .min(999);
                    self.csi_has_digit = true;
                }
                b';' => self.push_csi_param(),
                b'?' => self.csi_private = true,
                0x20..=0x2F => {} // intermediates: consumed, ignored
                0x40..=0x7E => {
                    self.push_csi_param();
                    self.dispatch_csi(b);
                    self.state = ParseState::Normal;
                }
                _ => self.state = ParseState::Normal, // abort
            },
        }
    }

    /// Feed a byte slice through the parser.
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_byte(b);
        }
    }

    /// Push the in-progress CSI parameter (0 when no digits were
    /// seen, e.g. `ESC[;31m` has first parameter 0).
    fn push_csi_param(&mut self) {
        if self.csi_count < MAX_CSI_PARAMS {
            self.csi_params[self.csi_count] = if self.csi_has_digit {
                self.csi_current
            } else {
                0
            };
            self.csi_count += 1;
        }
        self.csi_current = 0;
        self.csi_has_digit = false;
    }

    /// `i`-th CSI parameter (0 when missing).
    fn csi_param(&self, i: usize) -> u16 {
        if i < self.csi_count {
            self.csi_params[i]
        } else {
            0
        }
    }

    /// `i`-th CSI parameter, with 0 meaning `default` (the VT
    /// convention for cursor moves and positions).
    fn csi_param_or(&self, i: usize, default: u16) -> u16 {
        let p = self.csi_param(i);
        if p == 0 {
            default
        } else {
            p
        }
    }

    /// Apply one complete CSI sequence (private `ESC[?…` sequences
    /// are ignored wholesale).
    fn dispatch_csi(&mut self, final_byte: u8) {
        if self.csi_private {
            return;
        }
        match final_byte {
            b'm' => self.apply_sgr(),
            b'H' | b'f' => {
                let row = (self.csi_param_or(0, 1) as usize).saturating_sub(1);
                let col = (self.csi_param_or(1, 1) as usize).saturating_sub(1);
                self.set_cursor(row, col);
            }
            b'A' => {
                let n = self.csi_param_or(0, 1) as usize;
                let row = self.cursor_row.saturating_sub(n);
                self.set_cursor(row, self.cursor_col);
            }
            b'B' => {
                let n = self.csi_param_or(0, 1) as usize;
                let row = (self.cursor_row + n).min(self.rows.saturating_sub(1));
                self.set_cursor(row, self.cursor_col);
            }
            b'C' => {
                let n = self.csi_param_or(0, 1) as usize;
                let col = (self.cursor_col + n).min(self.cols.saturating_sub(1));
                self.set_cursor(self.cursor_row, col);
            }
            b'D' => {
                let n = self.csi_param_or(0, 1) as usize;
                let col = self.cursor_col.saturating_sub(n);
                self.set_cursor(self.cursor_row, col);
            }
            b'J' => match self.csi_param(0) {
                2 => self.clear_screen(),
                0 => self.clear_to_end_of_screen(),
                1 => self.clear_from_start_of_screen(),
                _ => {}
            },
            b'K' => match self.csi_param(0) {
                0 => self.clear_line_from_cursor(),
                1 => self.clear_line_to_cursor(),
                2 => self.clear_line(),
                _ => {}
            },
            _ => {} // unknown final: consumed, ignored
        }
    }

    /// Apply SGR parameters: 0 reset, 1 bold, 22 bold off, 30–37
    /// fg, 39 default fg, 40–47 bg, 49 default bg, 90–97 bright fg,
    /// 100–107 bright bg. An empty parameter list means `[0]`
    /// (`csi_param` returns 0 for missing entries, so no
    /// special-casing is needed beyond iterating at least once).
    fn apply_sgr(&mut self) {
        let count = self.csi_count.max(1);
        for i in 0..count {
            match self.csi_param(i) {
                0 => {
                    self.fg = Color::White;
                    self.bg = Color::Black;
                    self.bold = false;
                }
                1 => self.bold = true,
                22 => self.bold = false,
                30..=37 => self.fg = Color::from_base((self.csi_param(i) - 30) as u8),
                39 => self.fg = Color::White,
                40..=47 => self.bg = Color::from_base((self.csi_param(i) - 40) as u8),
                49 => self.bg = Color::Black,
                90..=97 => self.fg = Color::from_bright((self.csi_param(i) - 90) as u8),
                100..=107 => self.bg = Color::from_bright((self.csi_param(i) - 100) as u8),
                _ => {}
            }
        }
    }

    /// Print one character at the cursor (wrapping and scrolling),
    /// in the current colours. `0xFF` (or any byte the font does
    /// not cover) draws the solid block.
    fn put_char(&mut self, ch: u8) {
        self.erase_cursor();
        let eff_fg = if self.bold { self.fg.bright() } else { self.fg };
        let cell = Cell {
            ch,
            fg: eff_fg,
            bg: self.bg,
        };
        let idx = self.cursor_row * self.cols + self.cursor_col;
        self.cells[idx] = cell;
        self.fb
            .draw_glyph(self.cursor_col, self.cursor_row, ch, eff_fg.rgb(), self.bg.rgb());
        self.glyphs_drawn += 1;
        self.cursor_col += 1;
        if self.cursor_col >= self.cols {
            self.advance_line();
        }
        self.draw_cursor();
    }

    /// Move to the next line, scrolling when the screen is full.
    /// Does not touch the cursor drawing (callers erase/draw).
    fn advance_line(&mut self) {
        self.cursor_col = 0;
        if self.cursor_row + 1 >= self.rows {
            self.scroll_up();
        } else {
            self.cursor_row += 1;
        }
    }

    /// `\n`: next line.
    fn newline(&mut self) {
        self.erase_cursor();
        self.advance_line();
        self.draw_cursor();
    }

    /// Scroll the screen up one row: pixels via the framebuffer,
    /// cells via the shadow buffer, bottom row blanked.
    fn scroll_up(&mut self) {
        self.fb.scroll_up(1, self.bg.rgb());
        self.cells.copy_within(self.cols.., 0);
        let start = (self.rows - 1) * self.cols;
        for cell in &mut self.cells[start..] {
            *cell = Cell::blank(self.fg, self.bg);
        }
    }

    /// Clear the whole screen (cells + pixels) and home the cursor.
    pub fn clear_screen(&mut self) {
        self.erase_cursor();
        self.fb.fill(self.bg.rgb());
        for cell in self.cells.iter_mut() {
            *cell = Cell::blank(self.fg, self.bg);
        }
        self.cursor_col = 0;
        self.cursor_row = 0;
        self.draw_cursor();
    }

    /// Blank cells (and their pixels) from `from_col` to `to_col`
    /// inclusive on `row`, in the current background.
    fn blank_cell_range(&mut self, row: usize, from_col: usize, to_col: usize) {
        if row >= self.rows {
            return;
        }
        let from = from_col.min(self.cols.saturating_sub(1));
        let to = to_col.min(self.cols.saturating_sub(1));
        if from > to {
            return;
        }
        for col in from..=to {
            self.cells[row * self.cols + col] = Cell::blank(self.fg, self.bg);
            self.fb.clear_cell(col, row, self.bg.rgb());
        }
    }

    /// `ESC[0J`: clear from the cursor to the end of the screen.
    fn clear_to_end_of_screen(&mut self) {
        self.erase_cursor();
        self.blank_cell_range(self.cursor_row, self.cursor_col, self.cols - 1);
        for row in self.cursor_row + 1..self.rows {
            self.blank_cell_range(row, 0, self.cols - 1);
        }
        self.draw_cursor();
    }

    /// `ESC[1J`: clear from the start of the screen to the cursor.
    fn clear_from_start_of_screen(&mut self) {
        self.erase_cursor();
        for row in 0..self.cursor_row {
            self.blank_cell_range(row, 0, self.cols - 1);
        }
        self.blank_cell_range(self.cursor_row, 0, self.cursor_col);
        self.draw_cursor();
    }

    /// `ESC[0K`: clear from the cursor to the end of its line.
    fn clear_line_from_cursor(&mut self) {
        self.erase_cursor();
        self.blank_cell_range(self.cursor_row, self.cursor_col, self.cols - 1);
        self.draw_cursor();
    }

    /// `ESC[1K`: clear from the start of the line to the cursor.
    fn clear_line_to_cursor(&mut self) {
        self.erase_cursor();
        self.blank_cell_range(self.cursor_row, 0, self.cursor_col);
        self.draw_cursor();
    }

    /// `ESC[2K`: clear the whole cursor line.
    fn clear_line(&mut self) {
        self.erase_cursor();
        self.blank_cell_range(self.cursor_row, 0, self.cols - 1);
        self.draw_cursor();
    }

    /// Move the cursor, clamped to the screen.
    pub fn set_cursor(&mut self, row: usize, col: usize) {
        self.erase_cursor();
        self.cursor_row = row.min(self.rows.saturating_sub(1));
        self.cursor_col = col.min(self.cols.saturating_sub(1));
        self.draw_cursor();
    }

    /// Redraw one cell from the shadow buffer, optionally inverted
    /// (for the cursor).
    fn redraw_cell(&mut self, col: usize, row: usize, invert: bool) {
        let cell = self.cells[row * self.cols + col];
        let (fg, bg) = if invert {
            (cell.bg, cell.fg)
        } else {
            (cell.fg, cell.bg)
        };
        self.fb.draw_glyph(col, row, cell.ch, fg.rgb(), bg.rgb());
    }

    /// Draw the cursor: the cell under it, inverted.
    fn draw_cursor(&mut self) {
        self.redraw_cell(self.cursor_col, self.cursor_row, true);
    }

    /// Erase the cursor: the cell under it, drawn normally.
    fn erase_cursor(&mut self) {
        self.redraw_cell(self.cursor_col, self.cursor_row, false);
    }
}

impl fmt::Write for Terminal {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.write_bytes(s.as_bytes());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustos_fb::{FrameBufferInfo, PixelFormat};

    /// A 80x48 px framebuffer: 10 cols x 3 rows — small enough to
    /// see whole rows, big enough to test scrolling.
    fn test_terminal() -> Terminal {
        let info = FrameBufferInfo {
            byte_len: 80 * 48 * 4,
            width: 80,
            height: 48,
            pixel_format: PixelFormat::Bgr,
            bytes_per_pixel: 4,
            stride: 80,
        };
        let buf = alloc::vec![0u32; 80 * 48];
        let buf = alloc::boxed::Box::leak(buf.into_boxed_slice());
        let fb = unsafe { Framebuffer::new(buf.as_mut_ptr(), buf.len(), info) }.unwrap();
        Terminal::new(fb)
    }

    /// The text content of one row, as a String (cursor cell reads
    /// as its character — the cursor is only a pixel inversion).
    fn row_text(term: &Terminal, row: usize) -> alloc::string::String {
        let mut s = alloc::string::String::new();
        for col in 0..term.cols() {
            s.push(term.cell_at(row, col).unwrap().ch as char);
        }
        s
    }

    #[test]
    fn terminal_starts_blank_with_cursor_home() {
        let term = test_terminal();
        assert_eq!((term.cols(), term.rows()), (10, 3));
        assert_eq!(term.cursor(), (0, 0));
        assert_eq!(term.glyphs_drawn(), 0);
        assert_eq!(row_text(&term, 0), "          ");
        // The cursor is drawn (inverted blank cell): something is lit.
        assert!(term.lit_pixels() > 0);
    }

    #[test]
    fn plain_text_prints_and_cursor_advances() {
        let mut term = test_terminal();
        term.write_bytes(b"hi");
        assert_eq!(row_text(&term, 0), "hi        ");
        assert_eq!(term.cursor(), (0, 2));
        assert_eq!(term.glyphs_drawn(), 2);
        assert_eq!(term.cell_at(0, 0).unwrap().ch, b'h');
        assert_eq!(term.cell_at(0, 1).unwrap().ch, b'i');
        assert_eq!(term.cell_at(0, 0).unwrap().fg, Color::White);
        assert_eq!(term.cell_at(0, 0).unwrap().bg, Color::Black);
    }

    #[test]
    fn newline_and_carriage_return_work() {
        let mut term = test_terminal();
        term.write_bytes(b"ab\ncd\rE");
        assert_eq!(row_text(&term, 0), "ab        ");
        assert_eq!(row_text(&term, 1), "Ed        ");
        assert_eq!(term.cursor(), (1, 1));
    }

    #[test]
    fn backspace_and_tab_work() {
        let mut term = test_terminal();
        term.write_bytes(b"ab\x08c");
        assert_eq!(row_text(&term, 0), "ac        ");
        term.write_bytes(b"\tX");
        // Tab from col 2 jumps to col 8.
        assert_eq!(term.cell_at(0, 8).unwrap().ch, b'X');
    }

    #[test]
    fn wrapping_scrolls_when_full() {
        let mut term = test_terminal();
        // 10 cols x 3 rows: three full lines. The 30th character
        // wraps off the last row, so the screen has already
        // scrolled once by the time the write returns: row 0 is
        // the old row 1, row 1 the old row 2, row 2 blank.
        term.write_bytes(b"0123456789abcdefghijABCDEFGHIJ");
        assert_eq!(row_text(&term, 0), "abcdefghij");
        assert_eq!(row_text(&term, 1), "ABCDEFGHIJ");
        assert_eq!(row_text(&term, 2), "          ");
        term.write_bytes(b"!");
        assert_eq!(row_text(&term, 0), "abcdefghij");
        assert_eq!(row_text(&term, 1), "ABCDEFGHIJ");
        assert_eq!(row_text(&term, 2), "!         ");
    }

    #[test]
    fn sgr_colours_and_reset() {
        let mut term = test_terminal();
        term.write_bytes(b"\x1b[31mR\x1b[0mN");
        assert_eq!(term.cell_at(0, 0).unwrap().fg, Color::Red);
        assert_eq!(term.cell_at(0, 1).unwrap().fg, Color::White);
        term.write_bytes(b"\x1b[42mG");
        assert_eq!(term.cell_at(0, 2).unwrap().bg, Color::Green);
        // Bold upgrades the foreground to bright at draw time.
        term.write_bytes(b"\x1b[1;32mB");
        assert_eq!(term.cell_at(0, 3).unwrap().fg, Color::BrightGreen);
        // 22 clears bold; 39/49 restore defaults.
        term.write_bytes(b"\x1b[22;39;49mD");
        assert_eq!(term.cell_at(0, 4).unwrap().fg, Color::White);
        assert_eq!(term.cell_at(0, 4).unwrap().bg, Color::Black);
        // Bright colours directly.
        term.write_bytes(b"\x1b[93;103mY");
        assert_eq!(term.cell_at(0, 5).unwrap().fg, Color::BrightYellow);
        assert_eq!(term.cell_at(0, 5).unwrap().bg, Color::BrightYellow);
    }

    #[test]
    fn sgr_empty_means_reset() {
        let mut term = test_terminal();
        term.write_bytes(b"\x1b[31mR\x1b[mN");
        assert_eq!(term.cell_at(0, 0).unwrap().fg, Color::Red);
        assert_eq!(term.cell_at(0, 1).unwrap().fg, Color::White);
    }

    #[test]
    fn clear_screen_empties_and_homes() {
        let mut term = test_terminal();
        term.write_bytes(b"hello\nworld");
        term.write_bytes(b"\x1b[2J");
        assert_eq!(row_text(&term, 0), "          ");
        assert_eq!(row_text(&term, 1), "          ");
        assert_eq!(term.cursor(), (0, 0));
        term.write_bytes(b"x");
        assert_eq!(row_text(&term, 0), "x         ");
    }

    #[test]
    fn cursor_position_and_moves() {
        let mut term = test_terminal();
        term.write_bytes(b"\x1b[2;3H");
        assert_eq!(term.cursor(), (1, 2));
        term.write_bytes(b"\x1b[2C");
        assert_eq!(term.cursor(), (1, 4));
        term.write_bytes(b"\x1b[1B");
        assert_eq!(term.cursor(), (2, 4));
        term.write_bytes(b"\x1b[1A");
        assert_eq!(term.cursor(), (1, 4));
        term.write_bytes(b"\x1b[3D");
        assert_eq!(term.cursor(), (1, 1));
        // Moves clamp at the edges, never run off the screen.
        term.write_bytes(b"\x1b[99A\x1b[99D");
        assert_eq!(term.cursor(), (0, 0));
        term.write_bytes(b"\x1b[99B\x1b[99C");
        assert_eq!(term.cursor(), (2, 9));
        // Bare H homes.
        term.write_bytes(b"\x1b[H");
        assert_eq!(term.cursor(), (0, 0));
    }

    #[test]
    fn erase_line_variants() {
        let mut term = test_terminal();
        term.write_bytes(b"012345678");
        term.write_bytes(b"\x1b[1;4H\x1b[K");
        assert_eq!(row_text(&term, 0), "012       ");
        term.write_bytes(b"\x1b[2K");
        assert_eq!(row_text(&term, 0), "          ");
        term.write_bytes(b"\x1b[1;1Habcdefgh");
        assert_eq!(row_text(&term, 0), "abcdefgh  ");
        term.write_bytes(b"\x1b[1;6H\x1b[1K");
        // EL 1 clears from the start of the line through the cursor
        // cell itself (cols 0..=5), so 'g' and 'h' survive at 6,7.
        assert_eq!(row_text(&term, 0), "      gh  ");
    }

    #[test]
    fn erase_screen_variants() {
        let mut term = test_terminal();
        term.write_bytes(b"012345678\nabcdefghi\nABCDEFGHI");
        term.write_bytes(b"\x1b[2;5H\x1b[0J");
        assert_eq!(row_text(&term, 0), "012345678 ");
        assert_eq!(row_text(&term, 1), "abcd      ");
        assert_eq!(row_text(&term, 2), "          ");
        term.write_bytes(b"\x1b[2J");
        term.write_bytes(b"012345678\nabcdefghi\nABCDEFGHI");
        term.write_bytes(b"\x1b[2;5H\x1b[1J");
        assert_eq!(row_text(&term, 0), "          ");
        assert_eq!(row_text(&term, 1), "     fghi ");
        assert_eq!(row_text(&term, 2), "ABCDEFGHI ");
    }

    #[test]
    fn unknown_and_private_sequences_are_consumed_not_printed() {
        let mut term = test_terminal();
        term.write_bytes(b"\x1b[?25lX\x1b[2;5HX");
        // "?25l" (hide cursor) and the position are consumed; only
        // the two X's print: the first at home, the second at (1,4).
        assert_eq!(term.cell_at(0, 0).unwrap().ch, b'X');
        assert_eq!(term.cell_at(1, 4).unwrap().ch, b'X');
        assert_eq!(term.glyphs_drawn(), 2);
        // An escape split across two writes still parses: the
        // parameter bytes arrive first, the final byte later.
        term.write_bytes(b"\x1b[31");
        term.write_bytes(b"mR");
        assert_eq!(term.cell_at(1, 5).unwrap().ch, b'R');
        assert_eq!(term.cell_at(1, 5).unwrap().fg, Color::Red);
    }

    #[test]
    fn non_ascii_bytes_draw_blocks_not_text() {
        let mut term = test_terminal();
        // The em dash in the shell's help text is 3 UTF-8 bytes.
        term.write_bytes("—".as_bytes());
        assert_eq!(term.glyphs_drawn(), 3);
        assert_eq!(term.cell_at(0, 0).unwrap().ch, 0xFF);
        assert_eq!(term.cell_at(0, 1).unwrap().ch, 0xFF);
        assert_eq!(term.cell_at(0, 2).unwrap().ch, 0xFF);
    }

    #[test]
    fn cursor_does_not_erase_text_it_sits_on() {
        let mut term = test_terminal();
        term.write_bytes(b"AB");
        // Move back onto 'B': the cursor inverts it, the cell
        // still holds 'B' underneath.
        term.write_bytes(b"\x1b[D");
        assert_eq!(term.cell_at(0, 1).unwrap().ch, b'B');
        term.write_bytes(b"\x1b[C");
        assert_eq!(term.cell_at(0, 1).unwrap().ch, b'B');
        assert_eq!(row_text(&term, 0), "AB        ");
    }

    #[test]
    fn fmt_write_feeds_the_parser() {
        use core::fmt::Write;
        let mut term = test_terminal();
        write!(term, "n={}", 42).unwrap();
        assert_eq!(row_text(&term, 0), "n=42      ");
        write!(term, "\x1b[31mR").unwrap();
        assert_eq!(term.cell_at(0, 4).unwrap().fg, Color::Red);
    }

    #[test]
    fn checksum_and_lit_pixels_track_rendering() {
        let term = test_terminal();
        let c0 = term.checksum();
        assert_eq!(term.checksum(), c0);
        let mut term = term;
        term.write_bytes(b"hello");
        assert_ne!(term.checksum(), c0);
        assert_eq!(term.checksum(), term.checksum());
        assert!(term.lit_pixels() > 0);
    }
}
