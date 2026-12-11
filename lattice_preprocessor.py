from enum import Enum
from datetime import datetime
import logging

import numpy as np
import cvxpy as cp

from scipy.sparse import csc_matrix
from scipy.sparse.linalg import lsqr
from scipy.optimize import Bounds, LinearConstraint, milp

logging.basicConfig(
    filename = f"lattice_encoding_{datetime.now().strftime("%m%d%H%M%S")}.log",
    filemode = "a",
    encoding = "utf-8",
    level = logging.DEBUG,
    format = "%(asctime)s - %(levelname)s - %(message)s",
    datefmt = "%Y-%m-%d %H:%M:%S"
)


# Class that defines operations for creating a lattice fit to a dataset, and reducing such a lattice as desired
class LatticePreprocessor(object):


    # The actual lattice object, defined by m basis vectors of dimension n
    class Lattice(object):
        def __init__(self, m: int, n: int):
            self.m = m
            self.n = n
            self.basis = np.array([[0.0 for j in range(n)] for i in range(m)])

        # Get a scipy sparse representation of the basis
        def get_sparse(self):
            return csc_matrix(self.basis)

        def __getitem__(self, item):
            return self.basis[item]


    class DistanceMetrics(Enum):
        EUCLIDEAN = 1
        MANHATTAN = 2
        COSINE = 3


    def __init__(self, distance_metric: DistanceMetrics = DistanceMetrics.EUCLIDEAN):
        self.lattice = None
        self.encoding = None
        self.encoding_weights = None
        self.encoding_labels = None
        self.num_labels = 0
        self.distance_metric = distance_metric

        # When basis reduction is applied, we need to keep the transformation used
        self.is_reduced = False
        self.transformation = None


    # Given a training set of high-dimensional data, construct a 'lattice of best fit' and encode the data into it
    def to_lattice_lazy(self, data: np.ndarray, labels: np.ndarray, k: int = 2):

        num_encodable = 0
        num_nonencodable = 0

        logging.info("Encoding process started")

        # For data:
        # shape[0] = number of data points
        # shape[1] = number of rows per data point
        # shape[2] = number of columns per data point (should =shape[1], since data is square for now)

        # For efficiency, we manually size arrays to k * #datapoints, since this is the maximum size they could have,
        # and shrink them to fit afterward
        max_size = data.shape[0] * k
        self.encoding_weights = np.zeros(max_size).astype(np.float16) #[np.float16(0.0) for i in max_range]
        self.encoding_labels = np.zeros(max_size).astype(np.int16) #[np.int16(0) for i in max_range]

        # Take the first data point as the lattice's starting basis
        self.lattice = self.Lattice(data.shape[1], data.shape[2])
        self.lattice.basis = data[0]

        # Thus the first data point is encoded with a vector of 1s
        self.encoding = np.zeros((max_size, data.shape[2])).astype(np.int16)
        self.encoding[0] = np.ones(data.shape[2])

        # Now we iterate through the rest of the data points
        idx_ptr = 1
        for i in range(len(data) - 1):
            pt = data[i + 1]
            label = labels[i + 1]

            # Perform component-wise division between the basis and the data point
            # If each resulting row consists of a single repeated element
            # (so the data row is a constant multiple of the basis row),
            # we can exactly encode the point

            sparse = self.lattice.get_sparse()
            div = np.column_stack([lsqr(sparse, pt[:, iii])[0] for iii in range(pt.shape[1])])

            # div = np.linalg.solve(self.lattice.basis, pt)
            #div = pt / self.lattice.basis #self.lattice.basis / pt
            #div = np.ndarray(np.round(div, 2).astype(np.float16))
            if np.all(div == div[:, [0]]):
                div = div[:, 0]

                logging.debug("Processing encodable point")
                num_encodable += 1

                # Look at each row of the data point individually
                for j in pt.shape[0]:

                    # If the division gave us an integer x, then x * pt[j] = L[j],
                    # so we assign x to the jth entry in the encoding vector
                    if div[j] == np.int_(div[j]):
                        self.encoding[idx_ptr, j] = div[j]

                    # Otherwise, the division gave us q = x/y s.t. x * pt[j] = y * L[j],
                    # so we must 'tighten' the lattice (dividing L[j] by y) to include pt[j]
                    else:
                        x = np.ceil(div[j])
                        y = x / div[j]

                        self.lattice[j] /= y
                        self.encoding[idx_ptr, j] = x

                        # We must adjust all previously encoded data points
                        # (hence the lazy aspect of this algorithm)
                        for i_ in range(idx_ptr):
                            self.encoding[i_, j] = (self.encoding[i_, j] * y).astype(np.int_)

                self.encoding_weights[idx_ptr] = 1.0
                self.encoding_labels[idx_ptr] = label
                idx_ptr += 1
                continue

            # If the division doesn't work out so nicely, we cannot exactly encode the point,
            # so we will use FORGETFUL ENCODING!!!
            logging.debug("Processing non-encodable point")
            num_nonencodable += 1

            pt_encs, pt_weights = self.encode_forgetful(pt, k)
            for i_ in range(k):
                self.encoding[idx_ptr] = pt_encs[i_]
                self.encoding_weights[idx_ptr] = pt_weights[i_]
                self.encoding_labels[idx_ptr] = label
                idx_ptr += 1

        # Now shrink the created matrices to get rid of unused space at the end
        self.encoding = self.encoding[:idx_ptr, :]
        self.encoding_weights = self.encoding_weights[:idx_ptr]
        self.encoding_labels = self.encoding_labels[:idx_ptr]

        self.num_labels = np.unique(self.encoding_labels).shape[0]

        logging.info(f"Training finished, processed a total of {num_encodable} easily encodable points "
                     f"and {num_nonencodable} non-encodable points; found {self.num_labels} classes in total")


    # Given a data point that doesn't perfectly fit in the lattice, approximate it using k nearby lattice points
    def encode_forgetful(self, pt: np.ndarray, k):

        pts = np.zeros((k, pt.shape[0], pt.shape[1]))
        pt_encs = np.zeros((k, pt.shape[1]))
        pt_dists = np.zeros(k)
        pt_weights = np.zeros(k).astype(np.float16)

        # Look for a point that is close to the query point,
        # while begin far from other close points selected in previous iterations
        for i in range(k):
            logging.debug(f"i = {i}")
            pts[i] = self.find_close_with_penalty(pt, pts[:i], 1 / (i + 1))
            pt_dists[i] = self.get_dist(pt, pts[i]) # FIXME: probably don't redo distance calculations

            # Go ahead and encode the close point in the lattice
            # This is easy, since it was found as an integer linear combination of basis vectors
            # FIXME: some repeated logic from above
            sparse = self.lattice.get_sparse()
            div = np.column_stack([lsqr(sparse, pts[i][:, j])[0] for j in range(pts[i].shape[1])])
            # div = lsqr(self.lattice.get_sparse(), pts[i])
            # div = pts[i] / self.lattice.basis
            div = div[:, 0]
            for j in range(pts[i].shape[0]):
                pt_encs[i, j] = div[j]


        # The points are weighted so closer points get a larger weight
        total_dists = np.sum(pt_dists)
        for i in range(k):
            pt_weights[i] = 1 - pt_dists[i] / total_dists

        return pt_encs, pt_weights


    # Given a query point, find a close point contained in the lattice
    # (since it is not always practical to find the closest point, we may need to approximate this)
    def find_close(self, pt: np.ndarray) -> np.ndarray:

        B = self.lattice.basis

        # If we are using Euclidean distance, this becomes sliiiiiightly difficult (NP-hard)
        if self.distance_metric == self.DistanceMetrics.EUCLIDEAN:
            v = cp.Variable(B.shape[1], integer = True)
            objective = cp.Minimize(cp.sum_squares(B @ v - pt))
            problem = cp.Problem(objective)

            problem.solve(solver = cp.SCIP)

            coeffs = np.round(v.value).astype(int)
            close_pt = B @ coeffs
            return close_pt

        # If we are using Manhattan distance, we can use a scipy optimizer
        if self.distance_metric == self.DistanceMetrics.MANHATTAN:

            logging.debug("Beginning optimization process for current point (using Manhattan distance)")

            c = np.concatenate([np.zeros(B.shape[1]), np.ones(B.shape[0])])
            integrality = np.concatenate([np.ones(B.shape[1]), np.zeros(B.shape[0])])

            bounds = Bounds(
                np.concatenate([np.full(B.shape[1], -np.inf), np.zeros(B.shape[0])]),
                np.full(B.shape[0] + B.shape[1], np.inf)
            )

            I = np.eye(B.shape[0])
            M = np.block([[B, -I], [-B, -I]])

            weights = np.zeros((B.shape[1], pt.shape[1]), dtype = np.int_)

            for i in range(pt.shape[1]):

                logging.debug(f"Handling basis vector {i}")

                col = pt[:, i]
                rhs = np.concatenate([col, -col])
                constraints = LinearConstraint(M, -np.inf, rhs)
                solution = milp(c = c, integrality = integrality, bounds = bounds, constraints = constraints)

                if solution.x is None:
                    logging.debug(f"Using stand-in because of status code {solution.status}: {solution.message}")
                    fallback, _, _, _ = np.linalg.lstsq(B, pt[:, i], rcond = None)
                    weights[:, i] = np.round(fallback).astype(np.int_)
                else:
                    weights[:, i] = np.round(solution.x[:B.shape[1]]).astype(np.int_)

            closest_pt = (B @ weights).reshape(B.shape[0], B.shape[1])
            # manhattan_dist = np.sum(np.abs(closest_pt - pt))
            return closest_pt

        # TODO
        else:
            raise NotImplementedError


    # Given a query point and a list of points to stay away from, find a lattice point close to the query points,
    # but not close to the avoidance points
    def find_close_with_penalty(self, pt: np.ndarray, avoidance: np.ndarray,
                                weight: float = 0.5) -> np.ndarray:

        # 'Push' the query point away from the avoidance list
        pt = pt.astype(np.float32)
        for a in avoidance:
            pt += np.linalg.norm(pt - a) * weight

        # Find the closest point to the re-evaluated query point
        return self.find_close(pt)


    # Get the distance between two points, according to a chosen distance metric
    def get_dist(self, pt1, pt2) -> float:

        match self.distance_metric:
            case self.DistanceMetrics.EUCLIDEAN:
                return float(np.linalg.norm(pt1 - pt2))
            case self.DistanceMetrics.MANHATTAN:
                return np.sum(np.abs(pt1 - pt2))
            case self.DistanceMetrics.COSINE:
                return 1 - np.dot(pt1, pt2) / (np.linalg.norm(pt1) * np.linalg.norm(pt2))



    # Given a coefficient vector, return the point it represents based on the lattice
    def decode(self, encoding: np.ndarray):
        return encoding @ self.lattice.basis


    # Given a new data point, classify it according to the class of k nearby points previously encoded
    def classify(self, pt: np.ndarray, k: int) -> int:

        logging.debug(f"Classifying point {pt} ...")

        neighbor_classes = np.zeros(k)
        neighbor_dists = np.full(k, np.inf)

        # If the basis has been reduced, apply the reduction transformation to this point
        if self.is_reduced:
            pt = pt @ self.transformation

        # Yeah, sure, look at every single point, that won't go horribly
        # It does work (finds the k closest points with known classes)
        # but does so by looping through the entire dataset
        for i in range(self.encoding.shape[0]):
            new_enc = self.encoding[i]
            new_pt = self.decode(new_enc)
            dist = self.get_dist(pt, new_pt)

            for j in range(neighbor_dists.shape[0]):
                if dist < neighbor_dists[j]:
                    neighbor_classes[j] = self.encoding_labels[i]
                    neighbor_dists[j] = dist
                    break

        # Weight each class according to its distance to the query point
        total_dist = np.sum(neighbor_dists)
        weights = np.zeros(k)
        for i in range(weights.shape[0]):
            weights[i] = neighbor_dists[i] / total_dist

        class_weights = np.zeros(self.num_labels)
        for i in range(weights.shape[0]):
            class_weights[int(neighbor_classes[i])] += weights[i]

        logging.debug(f"Found neighbor classes {neighbor_classes} and predicted {np.argmax(class_weights)}")

        # Classify the query point based on the majority class of the evaluated neighbors
        return int(np.argmax(class_weights))


    # Reduce the lattice's basis to a lower dimension using BKZ2 (should be done after fitting data to a lattice)
    # The transformation used to reduce the basis must be kept, as we need to apply it to new points to be classified
    def reduce(self):
        raise NotImplementedError