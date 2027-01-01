gpui: `PictureAdjust` adds VLC's Sharpen (`sharpen`) and Transform (`transform`, a
`PictureTransform`: quarter turns, half turn, flips and diagonal mirrors), drawn in the
surface shader on Metal, Direct3D 11 and wgpu. Code that builds a `PictureAdjust`
field by field adds the two fields, or takes them from `PictureAdjust::NONE`. When
`PictureTransform::swaps_sides` is true, fit the picture to its bounds with the
frame's width and height swapped.
