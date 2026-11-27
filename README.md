# rustos-tty

Terminal line discipline + VT escape handling over a `rustos-fb`
framebuffer, for the RustOS kernel console.

The `Terminal` owns the framebuffer and a shadow cell buffer (one
`Cell` per text cell: the character plus its effective colours).
Bytes fed to it are interpreted as a terminal would:

- printable ASCII prints at the cursor and advances it (wrapping and
  scrolling at the edges);
- `\n` / `\r` / backspace / tab behave as line discipline;
- CSI sequences are parsed by a small state machine and applied:
  SGR colours (`ESC[…m`, basic 8 + bright + reset), clear screen
  (`ESC[2J`, plus `0J`/`1J`), cursor position (`ESC[…H`/`f`),
  cursor moves (`ESC[…A/B/C/D`), erase line (`ESC[…K`).
  Unknown sequences (including private `ESC[?…` ones) are consumed
  and ignored, never printed and never stuck — the parser always
  returns to the ground state;
- non-ASCII bytes (>= `0x7F`, e.g. UTF-8 continuation bytes) draw a
  solid block, exactly like the VGA console's `0xFE`: this console
  is ASCII-only.

The cursor is drawn as the inverted cell under it (swapped
foreground/background) and erased by redrawing the cell from the
shadow buffer — moving the cursor never leaves artifacts and never
erases text.

## Wiring

The kernel's `fbcon` module holds the global `Terminal` (behind the
same `IrqGuard` + lock discipline as the serial and VGA consoles —
lock order serial → VGA → TTY, never the reverse). Every kernel
`println!` is mirrored to the framebuffer through `vga::_print`,
and every userspace `write` syscall on fd 1 is mirrored through
`KernelDevices::write_console`, so the shell's prompt, echo, and
output render through the TTY layer too. Serial output is
unchanged and is still the proof path: the kernel logs the
framebuffer geometry at init and a glyph/lit-pixel/checksum snapshot
to serial right after the ready line and again ~5 s in, so a
`-display none` boot can still prove the console renders.

To see the console directly, boot QEMU with a display instead of
`-display none`, e.g.:

```sh
qemu-system-x86_64 -machine q35,accel=tcg -m 512M \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive if=pflash,format=raw,file=/tmp/OVMF_VARS.fd \
  -drive format=raw,file=/media/infektedpc/1TB/Workspace/disk.img \
  -serial stdio -display gtk
```

(Copy `/usr/share/OVMF/OVMF_VARS_4M.fd` to `/tmp/OVMF_VARS.fd`
first — see the kernel README.)

## Limits

- ASCII only: UTF-8 multibyte characters render as one block per
  byte (the shell's `help` text contains an em dash, which shows as
  three blocks — same as on VGA).
- No scrollback buffer, no alternate screen, no save/restore cursor
  (`ESC[s`/`ESC[u`), no insert/delete line/character, no OSC.
- The shadow buffer needs the kernel heap: the kernel initialises
  the terminal after `init_heap`, so the first few boot lines (up to
  the heap test) never reach the framebuffer — they are on serial.

## Tests

`cargo test` — 16 tests over a small fake framebuffer (10 cols x 3
rows): printing, wrapping/scroll, SGR colours and reset, clear
screen, cursor position/moves (including clamping), erase line and
erase screen variants, unknown/private sequence consumption, split
escapes across writes, non-ASCII blocks, cursor non-destruction,
`fmt::Write`, checksum/lit-pixel tracking.
