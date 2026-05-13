from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.csgraph import connected_components
from collections import Counter
import numpy as np
from sklearn.preprocessing import LabelEncoder


class RelationshipMetric:
    """
    RelationshipMetrics can be used to capture how well an expected structure is reflected in the
    relationships captured by a DR method. 

    Interpretation:
    Precision
        Low - local neighborhoods do not reflect given labels
        High - local neighborhoods do reflect given labels
    Recall
        Low - given labels are not contained in a coherent group
        High - given labels are contained in coherent groups
    
    """
    def __init__(self, adjacency_matrix, labels):
        self.labels = np.array(labels)
        self.adjacency_matrix = adjacency_matrix

        if not isinstance(adjacency_matrix, csr_matrix):
            raise TypeError(
                f"Expected a CSR matrix (scipy.sparse.csr_matrix), "
                f"received {type(adjacency_matrix).__module__}.{type(adjacency_matrix).__name__}"
            )

        self.dataset_size = len(labels)
        self.class_sizes = Counter(labels)
        self.n_classes = len(np.unique(labels))

        self._tp_pp = np.zeros(self.dataset_size)           #weighted true positives for precision
        self._tp_pp_count = np.zeros(self.dataset_size)     #tp counts for recall
        self._fp_pp = np.zeros(self.dataset_size)           #weighted fp for precision
        self._fp_matrix_pp = np.zeros((self.dataset_size, self.n_classes))  #matrix containing fp per class, can be used for additional insight
        self._fn_pp_conn_component = np.zeros(self.dataset_size)    #fn counts when considering connected components
        self._fn_pp_conn_direct = np.zeros(self.dataset_size)       #fn counts when considering direct connections
        self.fp_pp_normalized = np.zeros((self.dataset_size, self.n_classes))   #fp matrix normalized, so that total sums to 1, can be used for additional insight

        self._calculate_tp_fp_pp()
        self._calculate_fn_pp()


    def get_precision(self):
        denominator = self._tp_pp + self._fp_pp
        ones_array = np.ones(self.dataset_size)
        zeros_array = np.zeros_like(self._fp_matrix_pp)
        precision_pp = np.divide(self._tp_pp, denominator, out=ones_array, where=denominator!=0)

        self.fp_pp_normalized = np.divide(
                self._fp_matrix_pp,
                denominator[:, np.newaxis],
                where=denominator[:, np.newaxis] != 0,
                out=zeros_array
        )

        return precision_pp
        
    def get_recall(self, alpha=0.5):
        denominator = self._tp_pp_count + (alpha * self._fn_pp_conn_direct + (1 - alpha) * self._fn_pp_conn_component)
        ones_array = np.ones(self.dataset_size)
        recall_pp = np.divide(self._tp_pp_count, denominator, out=ones_array, where=denominator > 0)
        return recall_pp
    
    def f_score(self, prec, rec, beta=1):
        return np.divide(
            ((1 + beta**2) * prec * rec),
            ((beta**2 * prec) + rec),
            out=np.zeros_like(prec),
            where=((prec != 0) | (rec != 0)),
        )

    def score_per_class(self, score_pp, y):
        sums = np.bincount(y, weights=score_pp)
        counts = np.bincount(y)
        return np.divide(sums, counts, out=np.zeros_like(counts, dtype=float), where=(counts != 0))

    def f_score_weight(self, prec, rec, y, beta=1, option='global', class_index=None):
        f_score_per_vertex = RelationshipMetric.f_score(self, prec, rec, beta)
        f_score_per_class = RelationshipMetric.score_per_class(self, f_score_per_vertex, y)
        
        if option == 'per point':
            return f_score_per_vertex
        if class_index is not None and option =='class':
            return f_score_per_class[class_index]
        elif class_index is None and option=='class':
            return f_score_per_class
        if option=='global':
            return np.sum(f_score_per_class)/len(np.unique(y))

    def _calculate_tp_fp_pp(self):
        for i in range(self.adjacency_matrix.shape[0]):
            start = self.adjacency_matrix.indptr[i]
            end = self.adjacency_matrix.indptr[i+1]

            neighbor_indices = self.adjacency_matrix.indices[start:end]
            weights = self.adjacency_matrix.data[start:end]
            neighbor_labels = self.labels[neighbor_indices]

            label_sums = np.bincount(
                neighbor_labels,
                weights = weights,
                minlength = self.n_classes
            )

            label_counts = np.bincount(
                neighbor_labels,
                minlength=self.n_classes
            )

            self._tp_pp[i] = label_sums[self.labels[i]]
            self._tp_pp_count[i] = label_counts[self.labels[i]]
            self._fp_matrix_pp[i] = label_sums
            self._fp_matrix_pp[i, self.labels[i]] = 0.0
            self._fp_pp[i] = label_sums.sum() - self._tp_pp[i]

    
    def _calculate_fn_pp(self):
        self._calculate_fn_conn_component()
        self._fn_pp_conn_direct = np.array([self.class_sizes[self.labels[i]] - 1 - self._tp_pp_count[i] for i in range(self.dataset_size)]) #TODO: vectorize?


    def _calculate_fn_conn_component(self):
        adj_mat_coo = self.adjacency_matrix.tocoo()
        mask = self.labels[adj_mat_coo.row] == self.labels[adj_mat_coo.col]

        filtered_row = adj_mat_coo.row[mask]
        filtered_col = adj_mat_coo.col[mask]
        filtered_data = adj_mat_coo.data[mask]

        adj_mat_filtered = coo_matrix((filtered_data, (filtered_row, filtered_col)), shape=self.adjacency_matrix.shape).tocsr()
        _, membership = connected_components(adj_mat_filtered, directed=False)
        component_sizes = np.bincount(membership)


        self._fn_pp_conn_component = np.array([(self.class_sizes[self.labels[i]] - component_sizes[membership[i]]) for i in range(self.dataset_size)])