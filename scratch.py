from v_a_head import V_A_Head
import torch

if __name__ == "__main__":
    model = V_A_Head()

    model.load_state_dict(torch.load("V_A_BERT.pth"))
    

    device = torch.device("mps")

    model.to(device)

    test1 = ["Rensselaer Polytechnic Institute was founded in 1824 as the nation's first technical research university."]
    test2 = ["I'm a tiny bit sad right now but I'll be okay soon."]
    test3 = ["I am so goddamn angry right now!!!!!!!!"]
    with torch.no_grad():
        # arr1 = model(test1, device).to(torch.device("cpu")).numpy()[0]
        # print(arr1)
        # print(model(test2, device))
        # print(model(test3, device))

        out1 = model(test1, device)
        print(f"Text: {test1}")
        print(f"\tValence: {out1[0][0]:.3f}")
        print(f"\tArousal: {out1[0][1]:.3f}")

        out2 = model(test2, device)
        print(f"Text: {test2}")
        print(f"\tValence: {out2[0][0]:.3f}")
        print(f"\tArousal: {out2[0][1]:.3f}")

        out3 = model(test3, device)
        print(f"Text: {test3}")
        print(f"\tValence: {out3[0][0]:.3f}")
        print(f"\tArousal: {out3[0][1]:.3f}")

    
    test = torch.nn.CrossEntropyLoss()

    print(type(test))