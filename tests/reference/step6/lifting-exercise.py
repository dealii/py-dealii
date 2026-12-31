import dealii as d
from python_reference import cell_integrator, disk

tria = disk()
space = d.FunctionSpace(tria, "Q", 2)
mapping = d.MappingQ1()
integrate = cell_integrator("numpy", space, mapping, d.QGauss(3))

def solve_with_boundary(value):
    builder = d.SystemAssembler(space, [d.DirichletBC(space, value, 0)], mapping=mapping)
    for cell in space.active_cells():
        builder.add(cell, *integrate(cell))
    system = builder.finalize()
    field = d.Function(space)
    d.solve(system, field, backend="cg", rtol=1e-12)
    return system, field.snapshot()[1]

zero_system, zero_values = solve_with_boundary(0.0)
unit_system, unit_values = solve_with_boundary(1.0)
