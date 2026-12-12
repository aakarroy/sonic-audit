import argparse
import librosa
from pathlib import Path
from dsp import digital_signal_processing
from sed_inference import inference
from visual_report import generate_visual_report
import os

def main():
    parser = argparse.ArgumentParser(description="Run end-to-end acoustic site noise audit.")
    parser.add_argument("--audio",required=True, help="Insert Path of Audio File")
    parser.add_argument("--model",default=r"Trial-2\ast_multilabel.pt",help="Insert Path of Model")
    parser.add_argument("--out",default=r"outputs",help=r"Outputs Directory Path")

    args = parser.parse_args()
    audio_path = Path(args.audio)
    model_path = Path(args.model)
    ouput_dir_path = Path(args.out)

    os.makedirs(ouput_dir_path,exist_ok=True)
    audio,sr = librosa.load(audio_path,sr=16000,mono=True)
    seconds,a_dbfs,total_sec = digital_signal_processing(audio,sr)

    json_path = ouput_dir_path / f"{audio_path.stem}_events.json"
    png_path = ouput_dir_path / f"{audio_path.stem}_report.png"

    events = inference(audio,sr,model_path,str(json_path))
    generate_visual_report(seconds,a_dbfs,events,total_sec,output_path= str(png_path),show=True,title=f"Site Acoustic Noise Audit — {audio_path.name}",)



