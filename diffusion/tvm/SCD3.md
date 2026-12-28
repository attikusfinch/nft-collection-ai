# SCD3 exporter contract

SCD2 with a finer latent. Only the differences are listed.

* Magic `SCD3`. The header has `"fine":2`. C is a multiple of 4 (target 128).
* Noise, Euler and D are unchanged. They work on an 8x8 grid with C channels.
* Before UP1 the clean latent is folded out with the usual pixel shuffle:
  `x16[ch, 2*r+dy, 2*c+dx] = x0[4*ch + 2*dy + dx, r, c]`, a 16x16 grid of C/4 channels.
* Decoder layers, all with `"edge":"repeat"` and one bias per row (`place` false):

      UP1  16x16  C/4 -> A      no shuffle
      UP2  16x16  A   -> 4B     pixel shuffle
      RGB  32x32  B   -> 48     as in SCD2

* Payload order, exponents, words, routes, skip and certificates are as in SCD2.

Target shape: C=128, H1=H2=160..224, U=V=H/4, A=96, B=48, T=4.
Reference: `layers.py` (`Decoder` with `fine=1`) and `export.py`.
