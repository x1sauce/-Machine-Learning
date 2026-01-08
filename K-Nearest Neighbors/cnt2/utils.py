import numpy as np
from knn import KNN

############################################################################
# DO NOT MODIFY CODES ABOVE 
############################################################################


# TODO: implement F1 score
def f1_score(real_labels, predicted_labels):
    """
    Information on F1 score - https://en.wikipedia.org/wiki/F1_score
    :param real_labels: List[int]
    :param predicted_labels: List[int]
    :return: float
    """
    assert len(real_labels) == len(predicted_labels)
    true_pos = sum(1 for real, pred in zip(real_labels, predicted_labels) if real == 1 and pred == 1)
    false_pos = sum(1 for real, pred in zip(real_labels, predicted_labels) if real == 0 and pred == 1)
    false_neg = sum(1 for real, pred in zip(real_labels, predicted_labels) if real == 1 and pred == 0)
    true_neg = sum(1 for real, pred in zip(real_labels, predicted_labels) if real == 0 and pred == 0)
    percision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
    recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
    if true_pos == 0:
        return 0.0
    return 2 * (percision * recall) / (percision + recall)

class Distances:
    @staticmethod
    # TODO
    def minkowski_distance(point1, point2):
        """
        Minkowski distance is the generalized version of Euclidean Distance
        It is also know as L-p norm (where p>=1) that you have studied in class
        For our assignment we need to take p=3
        Information on Minkowski distance - https://en.wikipedia.org/wiki/Minkowski_distance
        :param point1: List[float]
        :param point2: List[float]
        :return: float
        """
        if len(point1) != len(point2):
            raise ValueError("Points must have the same dimension")
        p = 3
        diff = np.abs(np.array(point1) - np.array(point2))
        distance = np.sum(diff ** p) ** (1 / p)
        return float(distance)

    @staticmethod
    # TODO
    def euclidean_distance(point1, point2):
        """
        :param point1: List[float]
        :param point2: List[float]
        :return: float
        """
        if len(point1) != len(point2):
            raise ValueError("Points must have the same dimension")
        diff = np.abs(np.array(point1) - np.array(point2))
        distance = np.sqrt(np.sum(diff ** 2))
        return float(distance)

    @staticmethod
    # TODO
    def cosine_similarity_distance(point1, point2):
        """
       :param point1: List[float]
       :param point2: List[float]
       :return: float
       """
        if len(point1) != len(point2):
            raise ValueError("Points must have the same dimension")
        x = np.array(point1)
        y = np.array(point2)
        norm_x = np.linalg.norm(x)
        norm_y = np.linalg.norm(y)
        if norm_x == 0 or norm_y == 0:
            return 1.0
        return 1 - float(np.dot(x, y) / (norm_x * norm_y))



class HyperparameterTuner:
    def __init__(self):
        self.best_k = None
        self.best_distance_function = None
        self.best_scaler = None
        self.best_model = None

    # TODO: find parameters with the best f1 score on validation dataset
    def tuning_without_scaling(self, distance_funcs, x_train, y_train, x_val, y_val):
        """
        In this part, you need to try different distance functions you implemented in part 1.1 and different values of k (among 1, 3, 5, ... , 29), and find the best model with the highest f1-score on the given validation set.
		
        :param distance_funcs: dictionary of distance functions (key is the function name, value is the function) you need to try to calculate the distance. Make sure you loop over all distance functions for each k value.
        :param x_train: List[List[float]] training data set to train your KNN model
        :param y_train: List[int] training labels to train your KNN model
        :param x_val:  List[List[float]] validation data
        :param y_val: List[int] validation labels

        Find the best k, distance_function (its name), and model (an instance of KNN) and assign them to self.best_k,
        self.best_distance_function, and self.best_model respectively.
        NOTE: self.best_scaler will be None.

        NOTE: When there is a tie, choose the model based on the following priorities:
        First check the distance function:  euclidean > Minkowski > cosine_dist 
		(this will also be the insertion order in "distance_funcs", to make things easier).
        For the same distance function, further break tie by prioritizing a smaller k.
        """
        
        # You need to assign the final values to these variables
        best_f1 = -1
        for dist_name, dist_func in distance_funcs.items():
            for k in range(1, 30, 2):
                model = KNN(k, dist_func)
                model.train(x_train, y_train)
                preds = model.predict(x_val)
                score = f1_score(y_val, preds)

                # Update best if score improved or tie-break rules apply
                if score > best_f1 or (
                    score == best_f1 and (
                        self._distance_priority(dist_name) < self._distance_priority(self.best_distance_function)
                        or (dist_name == self.best_distance_function and k < self.best_k)
                    )
                ):
                    best_f1 = score
                    self.best_k = k
                    self.best_distance_function = dist_name
                    self.best_model = model
        self.best_scaler = None

    # TODO: find parameters with the best f1 score on validation dataset, with normalized data
    def tuning_with_scaling(self, distance_funcs, scaling_classes, x_train, y_train, x_val, y_val):
        """
        This part is the same as "tuning_without_scaling", except that you also need to try two different scalers implemented in Part 1.3. More specifically, before passing the training and validation data to KNN model, apply the scalers in scaling_classes to both of them. 
		
        :param distance_funcs: dictionary of distance functions (key is the function name, value is the function) you need to try to calculate the distance. Make sure you loop over all distance functions for each k value.
        :param scaling_classes: dictionary of scalers (key is the scaler name, value is the scaler class) you need to try to normalize your data
        :param x_train: List[List[float]] training data set to train your KNN model
        :param y_train: List[int] train labels to train your KNN model
        :param x_val: List[List[float]] validation data
        :param y_val: List[int] validation labels

        Find the best k, distance_function (its name), scaler (its name), and model (an instance of KNN), and assign them to self.best_k, self.best_distance_function, best_scaler, and self.best_model respectively.
        
        NOTE: When there is a tie, choose the model based on the following priorities:
        First check scaler, prioritizing "min_max_scale" over "normalize" (which will also be the insertion order of scaling_classes). Then follow the same rule as in "tuning_without_scaling".
        """
        
        # You need to assign the final values to these variable
        best_k = None
        best_distance = None
        best_scaler = None
        best_model = None
        best_f1 = -1

        scaler_order = ["min_max_scale", "normalize"]
        distance_order = ["euclidean", "minkowski", "cosine_dist"]

        for scaler_name, ScalerClass in scaling_classes.items():
            scaler = ScalerClass()
            scaled_train = scaler(x_train)
            scaled_val = scaler(x_val)

            for dist_name, dist_func in distance_funcs.items():
                for k in range(1, 30, 2):
                    model = KNN(k, dist_func)
                    model.train(scaled_train, y_train)
                    preds = model.predict(scaled_val)
                    score = f1_score(y_val, preds)

                    if score > best_f1:
                        best_f1, best_scaler, best_distance, best_k, best_model = (
                            score, scaler_name, dist_name, k, model
                        )
                    elif score == best_f1:
                        current_scaler_priority = scaler_order.index(scaler_name)
                        best_scaler_priority = (
                            scaler_order.index(best_scaler) if best_scaler else 99
                        )
                        current_dist_priority = distance_order.index(dist_name)
                        best_dist_priority = (
                            distance_order.index(best_distance) if best_distance else 99
                        )

                        if current_scaler_priority < best_scaler_priority:
                            best_f1, best_scaler, best_distance, best_k, best_model = (
                                score, scaler_name, dist_name, k, model
                            )
                        elif current_scaler_priority == best_scaler_priority:
                            if current_dist_priority < best_dist_priority:
                                best_f1, best_scaler, best_distance, best_k, best_model = (
                                    score, scaler_name, dist_name, k, model
                                )
                            elif current_dist_priority == best_dist_priority and k < best_k:
                                best_f1, best_scaler, best_distance, best_k, best_model = (
                                    score, scaler_name, dist_name, k, model
                                )

        self.best_k = best_k
        self.best_distance_function = best_distance
        self.best_scaler = best_scaler
        self.best_model = best_model

    @staticmethod
    def _distance_priority(dist_name):
        if dist_name is None:
            return 99
        order = {"euclidean": 0, "minkowski": 1, "cosine_dist": 2}
        return order.get(dist_name, 99)

    @staticmethod
    def _scaler_priority(scaler_name):
        if scaler_name is None:
            return 99
        order = {"min_max_scale": 0, "normalize": 1}
        return order.get(scaler_name, 99)

class NormalizationScaler:
    def __init__(self):
        pass

    # TODO: normalize data
    def __call__(self, features):
        """
        Normalize features for every sample

        Example
        features = [[3, 4], [1, -1], [0, 0]]
        return [[0.6, 0.8], [0.707107, -0.707107], [0, 0]]

        :param features: List[List[float]]
        :return: List[List[float]]
        """
        normalized = []
        for vector in features:
            vector = np.array(vector, dtype=float)
            norm = np.linalg.norm(vector)
            if norm != 0:
                normalized.append((vector / norm).tolist())
            else:
                normalized.append(vector.tolist())
        return normalized


class MinMaxScaler:
    def __init__(self):
        pass

    # TODO: min-max normalize data
    def __call__(self, features):
        """
		For each feature, normalize it linearly so that its value is between 0 and 1 across all samples.
        For example, if the input features are [[2, -1], [-1, 5], [0, 0]],
        the output should be [[1, 0], [0, 1], [0.333333, 0.16667]].
		This is because: take the first feature for example, which has values 2, -1, and 0 across the three samples.
		The minimum value of this feature is thus min=-1, while the maximum value is max=2.
		So the new feature value for each sample can be computed by: new_value = (old_value - min)/(max-min),
		leading to 1, 0, and 0.333333.
		If max happens to be same as min, set all new values to be zero for this feature.
		(For further reference, see https://en.wikipedia.org/wiki/Feature_scaling.)

        :param features: List[List[float]]
        :return: List[List[float]]
        """
        arr = np.array(features, dtype=float)
        feature_min = arr.min(axis=0)
        feature_max = arr.max(axis=0)

        denom = feature_max - feature_min
        denom[denom == 0] = np.inf 

        scaled = (arr - feature_min) / denom
        scaled[:, denom == np.inf] = 0  

        return scaled.tolist()