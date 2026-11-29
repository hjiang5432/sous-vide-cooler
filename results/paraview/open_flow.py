from paraview.simple import *

path = r"C:\Users\haoji\Projects\sous-vide-cooler\results\paraview\flow.pvd"
source = OpenDataFile(path)

water = Threshold(Input=source)
water.Scalars = ["POINTS", "fluid"]
water.ThresholdMethod = "Between"
water.LowerThreshold = 0.5
water.UpperThreshold = 1.5

view = GetActiveViewOrCreate("RenderView")
view.UseColorPaletteForBackground = 0
view.Background = [0.15, 0.15, 0.15]
display = Show(water, view)
ColorBy(display, ("POINTS", "dye"))
dye_lut = GetColorTransferFunction("dye")
dye_lut.RescaleTransferFunction(0.0, 1.0)
display.SetScalarBarVisibility(view, True)
GetScalarBar(dye_lut, view).Title = "Water that left the jet"

# One streamline rake across each bath, above the cooker.
origin = 1.672167e-03
spacing = 3.344333e-03
nx, ny, gap = 150, 72, 24
names = ("corner", "short end", "long side", "center")
slots = ((0, 1), (1, 1), (0, 0), (1, 0))
for name, (col, row) in zip(names, slots):
    x0 = origin + col * (nx + gap) * spacing
    y0 = origin + row * (ny + gap) * spacing
    x1 = x0 + (nx - 1) * spacing
    y1 = y0 + (ny - 1) * spacing
    seed_y = y0 + 0.72 * (y1 - y0)
    streams = StreamTracer(Input=water, registrationName=f"stream_{name}")
    streams.SeedType = "Line"
    streams.SeedType.Point1 = [x0 + 0.01, seed_y, 0.0]
    streams.SeedType.Point2 = [x1 - 0.01, seed_y, 0.0]
    streams.SeedType.Resolution = 28
    streams.Vectors = ["POINTS", "velocity"]
    streams.MaximumStreamlineLength = 1.4
    streams.IntegrationDirection = "BOTH"
    tube = Show(streams, view)
    tube.DiffuseColor = [1.0, 1.0, 1.0]
    tube.LineWidth = 2.0

caption = Text(registrationName="labels")
caption.Text = "Top: corner, short end    Bottom: long side, center\nPlay moves the dye. White lines are the water path."
Show(caption, view)

view.CameraParallelProjection = 1
view.InteractionMode = "2D"
ResetCamera(view)
Render()

scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()
scene.AnimationTime = 4.0
Render()
