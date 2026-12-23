"""Read-only live training window. Closing it never stops the trainer."""
import argparse
import json
from pathlib import Path
import re
import tkinter as tk
from tkinter import ttk


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,default=Path('runs/expanded_large_training'))
    args=parser.parse_args()
    root=tk.Tk();root.title('Live training — expanded large Transformer')
    root.geometry('940x620');root.configure(bg='#151b25')
    tk.Label(root,text='Expanded large model • LIVE',font=('Segoe UI',21,'bold'),
             fg='#a8e6bf',bg='#151b25').pack(anchor='w',padx=24,pady=(20,8))
    tk.Label(root,text='This window refreshes every 2 seconds. Closing it does not stop training.',
             font=('Segoe UI',11),fg='#aab7c9',bg='#151b25').pack(anchor='w',padx=24)
    heading=tk.StringVar(value='Reading training status…')
    tk.Label(root,textvariable=heading,font=('Segoe UI',16,'bold'),fg='white',bg='#151b25').pack(anchor='w',padx=24,pady=(20,8))
    batch=tk.StringVar();tk.Label(root,textvariable=batch,font=('Segoe UI',12),fg='#a8e6bf',bg='#151b25').pack(anchor='w',padx=24)
    progress=ttk.Progressbar(root,mode='determinate',maximum=100)
    progress.pack(fill='x',padx=24,pady=12)
    metrics=tk.StringVar()
    tk.Label(root,textvariable=metrics,font=('Consolas',12),fg='#c7d7eb',bg='#151b25').pack(anchor='w',padx=24,pady=(0,12))
    log=tk.Text(root,bg='#0c111a',fg='#dbe7f5',font=('Consolas',11),relief='flat',wrap='word',state='disabled')
    log.pack(fill='both',expand=True,padx=24,pady=(0,18))
    state={}
    def refresh():
        try:
            state.update(json.loads((args.run_dir/'status.json').read_text()))
        except (OSError,ValueError):pass
        heading.set(f"Epoch {state.get('epoch',state.get('completed_epoch','—'))} / {state.get('max_epochs','—')}   |   {state.get('status','waiting').replace('_',' ')}")
        try:
            with (args.run_dir/'train.log').open('rb') as stream:
                stream.seek(0,2);length=stream.tell();stream.seek(max(0,length-12000))
                tail=stream.read().decode('utf-8',errors='replace')
            lines=tail.splitlines()[-20:]
            matches=list(re.finditer(r'\b(train|val) (\d+)/(\d+) \| loss ([0-9.]+)',tail))
            if matches:
                phase,current,total,loss=matches[-1].groups()
                batch.set(f"{'Training' if phase=='train' else 'Validation'} batch {current}/{total}   |   running average loss {loss}")
                progress['value']=100*int(current)/max(1,int(total))
            log.configure(state='normal');log.delete('1.0','end');log.insert('end','\n'.join(lines));log.see('end');log.configure(state='disabled')
        except OSError:pass
        try:
            history=json.loads((args.run_dir/'history.json').read_text())
            last=history[-1]
            metrics.set(f"Last completed epoch {last['epoch']}  |  train {last['train_loss']:.4f}  |  val {last['val_loss']:.4f}  |  lr {last['lr']:.2e}")
        except (OSError,ValueError,IndexError,KeyError):
            metrics.set('Epoch metrics appear after the first full epoch finishes.')
        root.after(2000,refresh)
    refresh();root.lift();root.attributes('-topmost',True)
    root.after(1500,lambda:root.attributes('-topmost',False))
    root.mainloop()


if __name__=='__main__':main()
