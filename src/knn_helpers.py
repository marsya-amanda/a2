import heapq
import random
random.seed(123)

def invert_table(table: list[list]):
    new_table = []

    for c in range(len(table[0])):
        new = []
        for r in range(len(table)):
            if len(table[r]) <= c:
                break
            new.append(table[r][c])
        new_table.append(new)
    return new_table

def one_hot_encode_col(col: list):
    all_vals = sorted(set(value for value in col if value != "test"))
    encoding_dict = {value: i for i, value in enumerate(all_vals)} # i for 1-hot placement

    encoded_col = []
    for value in col:
        if value == "test":
            encoded_col.append("test")
        else:
            encoded_value = [0 for i in range(len(all_vals))]
            encoded_value[encoding_dict[value]] = 1
            encoded_col.append(encoded_value)
    return encoded_col

def encode_table(table: list[list]):
    # takes in a table with row-table conversion
    # one-hot encoding?????
    inverted = invert_table(table)
    encoded = []
    
    for c in range(len(inverted) - 1):
        """joint_column = inverted[c].copy()
        joint_column.remove('test')
        encoding_dict = {name: i for i, name in enumerate(sorted(set(joint_column)))}
        encoding_dict['test'] = 'test'
        
        divisor = max(len(encoding_dict) - 1, 1)
        encoded_col = []
        for value in inverted[c]:
            if value == 'test':
                encoded_col.append('test')
            else:
                encoded_col.append(encoding_dict[value] / divisor)
        encoded.append(encoded_col) # can mutate in-place"""
        encoded.append(one_hot_encode_col(inverted[c]))
    encoded.append(inverted[-1])

    return invert_table(encoded)

def get_tables(train_contents: str, test_contents):
    train = train_contents.split("\n")
    test = test_contents.split("\n")
    table = []

    for line in train:
        newline = line.split(",")
        table.append(newline)
    
    if not train:
        return None
    
    delim = []
    for i in range(len(table[0])):
        delim.append('test')
    table.append(delim)

    for line in test:
        newline = line.split(",")
        table.append(newline)

    if not table:
        return None
    
    joint_encoded = encode_table(table)
    train.clear()
    test.clear()
    on_test = False
    for x in joint_encoded:
        if x[0] == 'test':
            on_test = True
            continue
        if on_test:
            test.append(x)
        else:
            train.append(x)
    
    return train, test


def get_distance(a: list, b: list):
    wide = min(len(a), len(b))
    sigma_d_sq = 0

    for i in range(wide):
        for j in range(len(a[i])):
            diff = 1
            if a[i][j] == "" and b[i][j] == "":
                diff = 1
            elif a[i][j] == "" and b[i][j] != "":
                diff = max(b[i][j], 1 - b[i][j])
            elif b[i][j] == "" and a[i][j] != "":
                diff = max(a[i][j], 1 - a[i][j])
            else:
                diff = a[i][j] - b[i][j]
            sigma_d_sq += diff ** 2
    
    return sigma_d_sq ** 0.5

def get_all_distances(train_table, new_data):
    all_dist = []
    
    for i in range(len(train_table)):
        neighbour = (get_distance(train_table[i][:-1], new_data), i, train_table[i][-1]) # dist, row, class
        all_dist.append(neighbour)
    
    return all_dist

def predict_one(train_table: list[list], new_data: list, k: int):
    neighbours = get_all_distances(train_table, new_data)
    #print(f"---\nneighbours: {neighbours}")

    if len(neighbours) < k:
        print("too big k")
        k = len(neighbours) # automatically limit
    heapq.heapify(neighbours) # min-heap format: (dist, row, class)
    occ = {}

    # k-nearest
    for i in range(k):
        n = heapq.heappop(neighbours)
        #print("curr neighbour: ", n)
        occ[n[2]] = occ.get(n[2], 0) + 1

    #print(f"new data: {new_data}")
    #print(f"occ: {occ}")

    most_common = max(occ, key = occ.get)
    if list(occ.values()).count(occ[most_common]) > 1:
        return "died"
    
    return most_common

def predict_all(train_contents, test_contents, k):
    # join contents
    train_table, test_table = get_tables(train_contents, test_contents)
    res = []

    for new_value in test_table:
        res.append(predict_one(train_table, new_value, k))

    return res