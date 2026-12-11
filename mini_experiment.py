from keras.datasets import mnist

from sklearn.metrics import accuracy_score

import time
import objsize

from lattice_classifier import LatticeClassifier

if __name__ == "__main__":

    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    assert X_train.shape == (60_000, 28, 28)
    assert X_test.shape == (10_000, 28, 28)
    assert y_train.shape == (60_000,)
    assert y_test.shape == (10_000,)

    start_time = time.perf_counter_ns()
    classifier = LatticeClassifier(2, 2, LatticeClassifier.DistanceMetrics.MANHATTAN)
    classifier.fit(X_train, y_train)
    train_end_time = time.perf_counter_ns()
    pred = classifier.predict(X_test)
    end_time = time.perf_counter_ns()

    train_time = train_end_time - start_time
    test_time = end_time - train_end_time
    final_size = objsize.get_deep_size(classifier)
    print("FORGETFUL LATTICE ENCODING")
    print(f"Time to train: {(train_time / 1_000_000):.4f} ms")
    print(f"Time to test all 10k examples: {(test_time / 1_000_000):.4f} ms")
    print(f"Final space used by the classifier: {final_size} bytes")
    print(f"Accuracy score: {accuracy_score(y_test, pred)}")