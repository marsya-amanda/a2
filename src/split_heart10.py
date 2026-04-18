import random

def to_table(df: str):
    df = df.strip().split("\n")
    table = []
    for line in df:
        table.append(line.strip().split(","))
    return table

def get_stratified_folds(df: str):
    table = to_table(df)
    n_fold = 10
    fold_size = len(table) // n_fold

    # group by
    died, survived = [], []
    for row in table:
        if row[-1] == "died":
            died.append(row)
        else:
            survived.append(row)
    
    # shuffle
    random.shuffle(died)
    random.shuffle(survived)

    # place into folds, write to file
    folds = [[] for _ in range(n_fold)]
    i = 0
    while i < len(table):
        row = None
        if i // 2 >= len(died) and i//2 < len(survived):
            folds[(i//2) % n_fold].append(survived[i//2])
            i += 1
        elif i // 2 >= len(survived) and i // 2 < len(died):
            folds[(i//2) % n_fold].append(died[i//2])
            i+= 1
        else:
            folds[(i//2) % n_fold].append(survived[i//2])
            folds[(i//2) % n_fold].append(died[i//2])
            i += 2

    random.shuffle(died)
    random.shuffle(survived)

    # write to file
    nf = open("./heart-folds.csv", "w+")
    for i in range(n_fold):
        nf.write(f"fold{i+1}\n")
        for row in folds[i]:
            nf.write(f"{",".join(row)}\n")
        nf.write("\n")
    nf.close()

    return

    
if __name__ == "__main__":
    fp = "./heart.csv"
    df = None

    try:
        with open(fp, "r") as f:
            df = f.read()
    except:
        print("can't read")
        exit(1)
    
    get_stratified_folds(df)