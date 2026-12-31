import dealii as d
from python_reference import cell_integrator, disk

tria = disk()
space = d.FunctionSpace(tria, "Q", 2)
mapping = d.MappingQ1()
integrate = cell_integrator("loops", space, mapping, d.QGauss(3))
builder = d.SystemAssembler(space, [d.DirichletBC(space, 0.0, 0)], mapping=mapping)
for index, cell in enumerate(space.active_cells()):
    local_matrix, local_rhs = integrate(cell)
    if index == 0:
        local_rhs = 2.0 * local_rhs
    builder.add(cell, local_matrix, local_rhs)
edited = builder.finalize()
