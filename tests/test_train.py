import pytest
import os
import torch
from model.train import APSClassifier
from model.dataloader import load_data_dataloader


def test_resume_training():

    train_loader,val_loader, _ , _ = load_data_dataloader()

    model_a = APSClassifier()
    
    model_a.fit(train_loader,val_loader,random_state=42, epochs=5, resume_train=False)

    assert model_a.last_epoch == 4, "Training did not complete the expected number of epochs."
    
    resume_train = APSClassifier()
    resume_train.fit(train_loader,val_loader,random_state=42, epochs=10, resume_train=True)

    assert resume_train.last_epoch == 9

def test_resume_training_comparison():


    def seeding():
       torch.manual_seed(42)
       return APSClassifier()

    for file in ["latest_model_42.pth", "best_model_42.pth"]:
        if os.path.exists(file):
            os.remove(file)
    train_loader,val_loader, _ , _ = load_data_dataloader()
    
    model_a = seeding()
    model_a.fit(train_loader,val_loader,random_state=42, epochs=10,resume_train=False)

    train_loader,val_loader, _ , _ = load_data_dataloader()
    model_b = seeding()
    model_b.fit(train_loader, val_loader, random_state=42, epochs=5)
    model_b = APSClassifier()
    print(os.path.exists("latest_model_42.pth"))
    print(model_b.optimizer.state)
    model_b.fit(train_loader,val_loader,random_state=42, epochs=10, resume_train=True)

    for key in model_a.state_dict():
      assert  torch.equal(model_a.state_dict()[key],model_b.state_dict()[key])