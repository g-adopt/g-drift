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
# angular radius below 60 degrees, which keeps the radial projection of a
# triangle onto its plane well conditioned. A point set in one cap or band of
# the sphere has a facet that spans the region without points and fails this
# check. A smaller hole is not detected: a hole and a strong local refinement
# cannot be told apart from the geometry alone.
MIN_FACET_DISTANCE = 0.5

# Tolerance on the barycentric weights that accepts a query on an edge or at
# a node of the triangle. Weights below it are set to 0.
WEIGHT_TOLERANCE = 1e-10

# Number of nearest triangle centres that are tested for each query. Most
# queries are found among them. The containing triangle was never beyond the
# 6th nearest centre for Fibonacci points, but it can rank 40th to 60th for
# the long, thin triangles of a latitude-longitude grid near the poles.
N_CANDIDATES = 8

# Maximum number of steps of the walk from triangle to triangle, for the
# queries not found among the candidates.
MAX_WALK_STEPS = 200

# Number of triangles tested at once in the search over all triangles, the
# last step for a query that the walk does not find.
FULL_SEARCH_CHUNK = 100_000


class NotGlobalError(ValueError):
    """The points do not cover the whole sphere."""


class RepeatedDirectionsError(ValueError):
    """Two or more points have the same direction."""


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

    Only the directions of the points are used, and the density of the
    points can vary. A region without data must be given as NaN values on
    points that cover the sphere, not as missing points. The interpolator
    refuses a point set with a triangle that spans 60 degrees or more (for
    example a regional set), but it does not detect smaller holes in the
    point set: a query inside such a hole gets values interpolated across
    the hole unless the caller sets a distance limit (see
    `nearest_vertex_chord`).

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
    RepeatedDirectionsError
        If a point is not a vertex of the convex hull of the unit vectors,
        that is two or more points have the same direction.
    NotGlobalError
        If a facet of the hull is closer than `MIN_FACET_DISTANCE` to the
        centre, that is a triangle spans 60 degrees or more.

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
            raise NotGlobalError(f"At least 4 points are needed to triangulate the sphere, not {n}")

        hull = ConvexHull(self.nodes)
        if len(hull.vertices) != n:
            raise RepeatedDirectionsError(
                f"{n - len(hull.vertices)} of {n} points are not vertices of the triangulation. "
                "The point set has repeated directions (for example a repeated pole point, or "
                "longitudes 0 and 360 in the same grid).")
        # hull.equations holds (normal, offset) with normal . x + offset <= 0
        # inside, so -offset is the distance of the facet plane from the centre.
        # The plane cuts the unit sphere in the circumcircle of the triangle.
        facet_distance = -hull.equations[:, 3]
        if facet_distance.min() < MIN_FACET_DISTANCE:
            raise NotGlobalError(
                "The points do not cover the whole sphere: a triangle of the convex hull spans "
                f"{np.degrees(np.arccos(np.clip(facet_distance.min(), -1, 1))):.0f} degrees or more "
                "(for example a regional point set). Use a global point set.")

        self.triangles = hull.simplices
        # neighbours[t, j] is the triangle across the edge opposite vertex j of t
        self._neighbours = hull.neighbors
        vertex_matrix = np.stack([self.nodes[self.triangles[:, i]] for i in range(3)], axis=2)
        self._inverse = np.linalg.inv(vertex_matrix)
        self._centre_tree = cKDTree(vertex_matrix.mean(axis=2))

    def _weights(self, triangles, q):
        return np.einsum("nij,nj->ni", self._inverse[triangles], q)

    def locate(self, query):
        """Find the containing triangle and the barycentric weights of query directions.

        The weights are those of the point where the ray from the centre
        through the query meets the plane of the triangle. They are not
        the weights of the arc lengths on the sphere. They are exact at the
        nodes and linear along each edge, so the interpolant is continuous.

        The search tests the `N_CANDIDATES` triangles with the nearest
        centres. For a query not found there, it walks from the best
        candidate to the neighbour across the edge opposite the most negative
        weight, for at most `MAX_WALK_STEPS` steps. A query still not found
        is tested against all triangles.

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
            If the test against all triangles finds no containing triangle
            for a query. The triangles of a global hull cover all directions,
            so this indicates a fault in the triangulation.
        """
        q = _unit_vectors(np.atleast_2d(query), "query")
        m = len(q)
        found_triangle = np.full(m, -1)
        weights = np.zeros((m, 3))

        def accept(points, triangles, w):
            ok = np.all(w >= -WEIGHT_TOLERANCE, axis=1)
            found_triangle[points[ok]] = triangles[ok]
            weights[points[ok]] = w[ok]
            return ok

        # Step 1: the triangles with the nearest centres. The best candidate
        # (largest smallest weight) is the start of the walk.
        k = min(N_CANDIDATES, len(self.triangles))
        _, candidates = self._centre_tree.query(q, k=k)
        candidates = candidates.reshape(m, k)
        todo = np.arange(m)
        best = candidates[:, 0].copy()
        best_min = np.full(m, -np.inf)
        for j in range(k):
            c = candidates[todo, j]
            w = self._weights(c, q[todo])
            ok = accept(todo, c, w)
            w_min = w.min(axis=1)
            better = w_min > best_min[todo]
            best[todo[better]] = c[better]
            best_min[todo[better]] = w_min[better]
            todo = todo[~ok]
            if len(todo) == 0:
                break

        # Step 2: walk across the triangulation.
        current = best[todo]
        for _ in range(MAX_WALK_STEPS):
            if len(todo) == 0:
                break
            w = self._weights(current, q[todo])
            ok = accept(todo, current, w)
            todo, current, w = todo[~ok], current[~ok], w[~ok]
            current = self._neighbours[current, np.argmin(w, axis=1)]

        # Step 3: all triangles, for the queries that the walk did not find.
        for i in todo:
            for start in range(0, len(self.triangles), FULL_SEARCH_CHUNK):
                w = self._inverse[start:start + FULL_SEARCH_CHUNK] @ q[i]
                ok = np.flatnonzero(np.all(w >= -WEIGHT_TOLERANCE, axis=1))
                if len(ok) > 0:
                    found_triangle[i] = start + ok[0]
                    weights[i] = w[ok[0]]
                    break

        not_found = np.count_nonzero(found_triangle < 0)
        if not_found > 0:
            raise RuntimeError(f"No containing triangle found for {not_found} of {m} query points.")

        # Weights within the tolerance of 0 are set to 0, so that a query at a
        # node or on an edge has exactly zero weight for the other vertices.
        weights[weights < WEIGHT_TOLERANCE] = 0.0
        weights /= weights.sum(axis=1, keepdims=True)
        return self.triangles[found_triangle], weights

    def nearest_vertex_chord(self, query, vertices):
        """Return the chord distance on the unit sphere from each query to the nearest of its vertices.

        Callers use it as the distance to the data, to return NaN for queries
        far from all nodes, for example inside a hole of the point set.

        Parameters
        ----------
        query : array_like, shape (M, 3)
            Cartesian positions. Only their directions are used.
        vertices : ndarray of int, shape (M, 3)
            The vertices that `locate` returned for `query`.

        Returns
        -------
        ndarray, shape (M,)
        """
        q = _unit_vectors(np.atleast_2d(query), "query")
        return np.linalg.norm(self.nodes[vertices] - q[:, np.newaxis, :], axis=2).min(axis=1)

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
            Interpolated values. A query gets NaN if a vertex of its triangle
            with a nonzero weight has the value NaN. A vertex with weight 0
            does not contribute, so a query at a node or on an edge between
            two valid nodes gets a value.
        """
        values = np.asarray(values)
        nodal = values[vertices]
        if values.ndim == 1:
            return np.where(weights > 0, weights * nodal, 0.0).sum(axis=1)
        return np.where(weights[:, :, np.newaxis] > 0, weights[:, :, np.newaxis] * nodal, 0.0).sum(axis=1)
