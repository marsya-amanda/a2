from a2.src.knn_helpers import predict_all

def classify_knn(training_file: str = "./train.csv", testing_file = "./test.csv", k = 3):
    """
    to classify a new, unlabelled example:
	- find nearest training data example using a *distance measure*
	- return the answer (class) associated with it
    - use the *k* closest example
	- majority voting of the *k* closest examples to take the decision
    - can be used also for regression tasks
    - edge case: check k <= rows
    """
    train_contents = ""
    test_contents = ""
    try:
        with open(training_file, 'r', encoding='utf-8') as file:
            train_contents = file.read()
    except Exception as e:
        print("can't read train file")
        return []
        
    try:
        with open(testing_file, 'r', encoding='utf-8') as file:
            test_contents = file.read()
    except Exception as e:
        print("can't read test file")
        return []
    
    return predict_all(train_contents, test_contents, k)


print(classify_knn())