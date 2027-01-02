# %% [markdown]
# # Moving grid fixture
#
# Each accepted state has a distinct physical time.

# %%
import sys
from pathlib import Path

if '--mpi' in sys.argv:
    from mpi4py import MPI

    world = MPI.COMM_WORLD
    rank, size = world.rank, world.size
else:
    world = None
    rank, size = 0, 1

folder = Path('output')
folder.mkdir(exist_ok=True)
times = (0., .2, 1.3)
for i in range(len(times)):
    x = rank + .2 * i
    pressure = " ".join(str(value + i + rank) for value in range(4))
    if '--missing' not in sys.argv or i != 1:
        (folder / f'grid-{i}-{rank}.vtu').write_text(
            '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian">'
            '<UnstructuredGrid><Piece NumberOfPoints="4" NumberOfCells="1">'
            '<PointData Scalars="pressure"><DataArray type="Float64" Name="pressure" format="ascii">'
            f'{pressure}</DataArray></PointData><Points>'
            '<DataArray type="Float64" NumberOfComponents="3" format="ascii">'
            f'{x} 0 0 {x + 1} 0 0 {x + 1} 1 0 {x} 1 0</DataArray></Points>'
            '<Cells><DataArray type="Int32" Name="connectivity" format="ascii">0 1 2 3</DataArray>'
            '<DataArray type="Int32" Name="offsets" format="ascii">4</DataArray>'
            '<DataArray type="UInt8" Name="types" format="ascii">9</DataArray>'
            '</Cells></Piece></UnstructuredGrid></VTKFile>', encoding='utf-8',
        )
if world is not None:
    world.Barrier()
if rank == 0:
    entries = []
    for i, t in enumerate(times):
        name = f'grid-{i}-0.vtu'
        if size > 1:
            name = f'grid-{i}.pvtu'
            pieces = ''.join(f'<Piece Source="grid-{i}-{r}.vtu"/>' for r in range(size))
            (folder / name).write_text(
                '<VTKFile type="PUnstructuredGrid" version="1.0" byte_order="LittleEndian">'
                '<PUnstructuredGrid GhostLevel="0"><PPointData Scalars="pressure">'
                '<PDataArray Name="pressure" type="Float64"/></PPointData>'
                '<PPoints><PDataArray type="Float64" NumberOfComponents="3"/></PPoints>'
                f'{pieces}</PUnstructuredGrid></VTKFile>', encoding='utf-8',
            )
        entries.append(f'<DataSet timestep="{t}" group="" part="0" file="{name}"/>')
    (folder / 'result.pvd').write_text(
        '<VTKFile type="Collection"><Collection>' + ''.join(entries) + '</Collection></VTKFile>',
        encoding='utf-8',
    )
    print(f'Accepted {len(times)} states from {size} rank(s)')
