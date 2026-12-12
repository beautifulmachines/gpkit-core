"An example to show off Breakdowns"

from pathlib import Path

from gpkit.breakdowns import Breakdowns
from gpkit.gpm import load

m = load(Path(__file__).with_name("uav.gpm"))
sol = m.solve(verbosity=0)
bds = Breakdowns(m, sol)

print("Cost breakdown (as seen in solution tables)")
print("==============")
bds.show("cost")

print("Variable breakdowns (note the two methods of access)")
print("===================")
(varkey,) = m.varkeys.keys("mission.outbound.C_D")
bds.show(varkey)
bds.show("aircraft.wing.W")

print("Combining the two above by increasing maxwidth")
print("----------------------------------------------")
bds.show("mission.outbound.C_D", maxwidth=105)

print("Model sensitivity breakdowns")
print("============================")
bds.show("model sensitivities")

print("Exhaustive variable breakdown traces (and configuration arguments)")
print("====================================")
# often useful as a reference point when reading traces
bds.show("aircraft.wing.W", height=12)
# includes factors, can be useful for reading traces as well
bds.show("aircraft.wing.W", showlegend=True)
print("\nPermissivity = 2 (the default)")
print("----------------")
bds.trace("aircraft.wing.W")
print("\nPermissivity = 1")
print("----------------")
bds.trace("aircraft.wing.W", permissivity=1)
