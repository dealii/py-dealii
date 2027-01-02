"""UFL coefficients backed by committed cell quadrature samples."""

from dealii_ufl.quadrature import QuadratureCoefficient

from .quadrature_data import QuadratureData


class QuadratureFunction(QuadratureCoefficient):
    """A UFL field whose values are stored on an ordered cell quadrature rule.

    Construct fresh storage with the mesh and rule, or use
    :meth:`from_data` to share a compatible `QuadratureData` dataset.
    """

    def __init__(self, tria, quadrature, *, shape=()):
        self._initialize(QuadratureData(tria, quadrature, shape=shape))

    def _initialize(self, data):
        data._validate()
        super().__init__(data.triangulation.ufl_domain(), data.values.shape[2:])
        self._data = data

    @classmethod
    def from_data(cls, data, *, copy=False):
        """Retain the dataset and share its storage, or copy it if requested."""
        if not isinstance(data, QuadratureData):
            raise TypeError("QuadratureFunction.from_data expects QuadratureData")
        result = cls.__new__(cls, data.triangulation)
        result._initialize(data.copy() if copy else data)
        return result

    @property
    def data(self):
        """The dataset committed values are read from at each assembly."""
        return self._data

    @property
    def triangulation(self):
        """The triangulation owning the samples."""
        return self._data.triangulation

    @property
    def shape(self):
        """The scalar, vector or tensor value shape."""
        return self.ufl_shape

    @property
    def quadrature(self):
        """The reference rule on which the samples are stored."""
        return self._data.quadrature

    @property
    def reference_cell(self):
        """The UFL reference cell name."""
        return self.triangulation.ufl_domain().ufl_cell().cellname

    @property
    def reference_points(self):
        """The ordered reference points of the stored samples."""
        return self._data.reference_points

    @property
    def values(self):
        """A read-only live view of committed samples."""
        return self._data.values

    def edit(self):
        """Edit and commit the backing dataset using its transaction."""
        return self._data.edit()

    def copy(self):
        """Create a new symbolic coefficient with independent values."""
        return type(self).from_data(self._data, copy=True)
