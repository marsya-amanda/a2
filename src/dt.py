from dt_helpers import predict_all

def classify_dt(training_file, testing_file):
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
    
    return predict_all(train_contents, test_contents)