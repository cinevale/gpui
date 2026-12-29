gpui: Draw 10-bit and HDR video surfaces. `CpuFormat::P010` frames and 10-bit
`CVPixelBuffer`s (`x420`, `xf20`) are accepted, and `VideoColor` carries the
primaries and transfer function: BT.2020 is converted to BT.709, and PQ and HLG
are tone mapped to SDR with the BT.2390 curve on the Metal and wgpu renderers.
Windows still show SDR output; HDR output to HDR displays isn't supported yet.
