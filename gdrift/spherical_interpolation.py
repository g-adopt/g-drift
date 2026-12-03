"""Linear interpolation in the triangles of a spherical Delaunay triangulation.

`SphericalLinearInterpolator` takes a set of points that covers the whole
sphere, triangulates their directions, and interpolates nodal values linearly
inside each triangle (P1). A query is done in two steps: `locate` finds the
triangle and the weights of each query direction, and `interpolate` applies
them to one or more fields. A caller with several fields on the same points
calls `locate` once and `interpolate` once for all of them.

The triangulation is the convex hull of the unit vectors, which for points on
a sphere is the spherical Delaunay triangulation. The interpolator is used by
the layered path of `gdrift.EarthModel3D` and by `gdrift.FibonacciGrid`.
"""

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

# Every facet plane of the hull must be at least this distance from the centre
# of the unit sphere. Equivalently, the circumcircle of each triangle has an
# angular radius below 60 degrees. A regional point set has a facet that
# spans the region without data and fails this check.
MIN_FACET_DISTANCE = 0.5

# Tolerance on the barycentric weights that accepts a query on an edge or at
# a node of the triangle.
WEIGHT_TOLERANCE = 1e-10

# Number of nearest triangle centres that are tested for each query, first
# with the usual count and then, for the queries not found, with the larger
# one. The containing triangle was never beyond the 6th nearest centre in
# tests with Fibonacci points.
N_CANDIDATES = 8
N_CANDIDATES_GUARD = 32


def _unit_vectors(points, name):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), not {points.shape}")
    norms = np.linalg.norm(points, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError(f"{name} must be finite and different from the origin")
    return points / norms[:, np.newaxis]


class SphericalLinearInterpolator:
    """Linear interpolation (P1) in the spherical Delaunay triangles of a point set.

    Only the directions of the points are used. The point set must cover the
    whole sphere. A regional point set is refused, because its triangulation
    has triangles that span the region without data.

    Memory: besides the triangles, the interpolator keeps the inverse of the
    3x3 matrix of vertices of each triangle (72 bytes per triangle) and a
    KD-tree of the triangle centres. A set of N points has 2N - 4 triangles,
    so the inverses take about 144 bytes per point (144 MB for 1e6 points).

    Parameters
    ----------
    points : array_like, shape (N, 3)
        Cartesian positions of the nodes. They are normalised to unit vectors.

    Raises
    ------
    ValueError
        If a point is not a vertex of the convex hull of the unit vectors
        (duplicate directions), or if a facet of the hull is closer than
        `MIN_FACET_DISTANCE` to the centre (a regional point set).

    Attributes
    ----------
    nodes : ndarray, shape (N, 3)
        Unit vectors of the nodes.
    triangles : ndarray, shape (2N - 4, 3)
        Node indices of each triangle.
    """

    def __init__(self, points):
        self.nodes = _unit_vectors(points, "points")
        n = len(self.nodes)
        if n < 4:
            raise ValueError(f"At least 4 points are needed to triangulate the sphere, not {n}")

        hull = ConvexHull(self.nodes)
        if len(hull.vertices) != n:
            raise ValueError(
                f"{n - len(hull.vertices)} of {n} points are not vertices of the triangulation. "
                "The point set has duplicate directions.")
        # hull.equations holds (normal, offset) with normal . x + offset <= 0
        # inside, so -offset is the distance of the facet plane from the centre.
        facet_distance = -hull.equations[:, 3]
        if facet_distance.min() < MIN_FACET_DISTANCE:
            raise ValueError(
                "The points do not cover the whole sphere: a triangle of the convex hull spans "
                f"{np.degrees(np.arccos(np.clip(facet_distance.min(), -1, 1))):.0f} degrees or more "
                "(for example a regional point set). Use a global point set.")

        self.triangles = hull.simplices
        vertex_matrix = np.stack([self.nodes[self.triangles[:, i]] for i in range(3)], axis=2)
        self._inverse = np.linalg.inv(vertex_matrix)
        self._centre_tree = cKDTree(vertex_matrix.mean(axis=2))

    def locate(self, query):
        """Find the containing triangle and the barycentric weights of query directions.

        The weights are those of the point where the ray from the centre
        through the query meets the plane of the triangle. They are not
        the weights of the arc lengths on the sphere. They are exact at the
        nodes and linear along each edge, so the interpolant is continuous.

        Parameters
        ----------
        query : array_like, shape (M, 3)
            Cartesian positions. Only their directions are used.

        Returns
        -------
        vertices : ndarray of int, shape (M, 3)
            Node indices of the containing triangle.
        weights : ndarray, shape (M, 3)
            Non-negative weights that sum to 1.

        Raises
        ------
        RuntimeError
            If no containing triangle is found for a query. This does not
            happen for a valid triangulation.
        """
        q = _unit_vectors(np.atleast_2d(query), "query")
        m = len(q)
        n_triangles = len(self.triangles)
        found_triangle = np.full(m, -1)
        weights = np.zeros((m, 3))

        todo = np.arange(m)
        for k in (N_CANDIDATES, N_CANDIDATES_GUARD):
            k = min(k, n_triangles)
            if len(todo) == 0:
                break
            _, candidates = self._centre_tree.query(q[todo], k=k)
            candidates = candidates.reshape(len(todo), k)
            for j in range(k):
                c = candidates[:, j]
                w = np.einsum("nij,nj->ni", self._inverse[c], q[todo])
                ok = np.all(w >= -WEIGHT_TOLERANCE, axis=1)
                accepted = todo[ok]
                found_triangle[accepted] = c[ok]
                weights[accepted] = w[ok]
                todo = todo[~ok]
                candidates = candidates[~ok]
                if len(todo) == 0:
                    break

        if len(todo) > 0:
            raise RuntimeError(
                f"No containing triangle found for {len(todo)} of {m} query points "
                f"in the {N_CANDIDATES_GUARD} nearest triangles.")

        weights = np.clip(weights, 0.0, None)
        weights /= weights.sum(axis=1, keepdims=True)
        return self.triangles[found_triangle], weights

    @staticmethod
    def interpolate(values, vertices, weights):
        """Apply the weights of `locate` to nodal values.

        Parameters
        ----------
        values : array_like, shape (N,) or (N, n_fields)
            Values at the nodes.
        vertices, weights : ndarray, shape (M, 3)
            The output of `locate`.

        Returns
        -------
        ndarray, shape (M,) or (M, n_fields)
            Interpolated values. A query gets NaN if a value at one of the
            three vertices of its triangle is NaN.
        """
        values = np.asarray(values)
        if values.ndim == 1:
            return np.einsum("mk,mk->m", weights, values[vertices])
        return np.einsum("mk,mkl->ml", weights, values[vertices])
