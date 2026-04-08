def Mean_Squared_Error(y_true, y_pred):
    loss = 0
    n = len(y_true)
    if len(y_true) != len(y_pred):
        return print("length mismatch")
    for i in range(n):
        num = y_true[i] - y_pred[i]
        loss += num * num
    loss = loss / n
    return loss


print(Mean_Squared_Error([2, 4, 6], [3, 5, 8]))
