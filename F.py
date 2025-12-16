
"""
@author: F
"""
import pickle
from faster_whisper import WhisperModel
import os
import torch
from pyannote.audio import Pipeline

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
device = torch.device("cuda") 



model = WhisperModel('ivrit-ai/faster-whisper-v2-d4')

""" wav_path = '/home/cudatest/Downloads/8001'
file_list = os.listdir(wav_path)
for wav_file in file_list:   
    segments, _ = model.transcribe(wav_path+"/"+wav_file,language='he', word_timestamps=True)   words = []
    for segment in segments:
        for word in segment.words:
            words.append({
                "word": word.word,
                "start": word.start,
                "end": word.end
            })
           
    print(''.join(w["word"] for w in words))
    pipeline = Pipeline.from_pretrained('pyannote/speaker-diarization-3.1', use_auth_token='')
    pipeline.to(device)
    diarization = pipeline(wav_path+"/"+wav_file, num_speakers=2)   speakers = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        speakers.append({
            "speaker": speaker,
            "start": turn.start,
            "end": turn.end
        })
        print(speaker)
    paragraphs=[]
   
  
    i=0
    if len(words)>0:
        for word in words:
            if speakers[0]['start']>word['start']:
                i+=1
            else:
                break
        text = ''.join([w["word"] for w in words[0:i]])
        words = words[i:]
            
        init_words = words
        
        word=words[0]
        paragraph = {'speaker': speakers[0].get('speaker'), 'text': '', 'start': word.get('start'), 'end': word.get('end')}
        text=''
        i=0
        j=0
        n = len(speakers)
        trial_index = 1
        next_trial_time = 45
        for speaker in speakers:
            paragraph['speaker'] = speaker['speaker']
            j+=1
            if j<n:
                speaker_end = speakers[j]['start']
            else:
                speaker_end = speaker['end']
            for word in words:
                i+=1
                # Insert trial label every 45 seconds
                if word['start'] >= next_trial_time:
                    text = text + f'\ntrial {trial_index}\n'
                    trial_index += 1
                    next_trial_time += 45
                if speaker['start']<=word['end']<=speaker_end:
                    paragraph['text'] = paragraph['text']+" "+(word["word"])
                    paragraph['end']=word['end']  
                    
                else:
                    
                    text=text+paragraph['speaker']+':'+paragraph['text']+'\n'
                    paragraph = {'speaker': speaker['speaker'], 'text': word["word"], 'start': word['start'], 'end': word['end']}
                    words = init_words[i-1:]
                    
                    break
        
        res = [w["word"] for w in init_words[i-2:]]
        text = text+''.join(res)
        print(text)
        l=len(wav_file)
        print(wav_file.title)
        text_file = open(wav_path+"/"+wav_file[:l-4]+ '.txt', "w")
        text_file.write(text)
        text_file.close()

 """
def test_func():
    import time
    
    audio_file = "/Users/michael/Documents/code/F/ClippedThenReattched_Recordings/Hebrew/Copy of Group 30_combined.wav"
    
    print("=" * 60)
    print("🎙️  TRANSCRIPTION STARTED")
    print("=" * 60)
    print(f"📁 File: {audio_file}")
    print(f"⏱️  Start time: {time.strftime('%H:%M:%S')}")
    print()
    
    print("🔄 Loading audio and starting transcription...")
    print("   (This may take a while depending on audio length)")
    start_time = time.time()
    
    segments, info = model.transcribe(audio_file, language='he', word_timestamps=True)
    
    print(f"✅ Transcription initiated in {time.time() - start_time:.2f}s")
    print(f"📊 Audio language: {info.language} (probability: {info.language_probability:.2%})")
    print(f"⏳ Audio duration: {info.duration:.2f} seconds ({info.duration/60:.1f} minutes)")
    print()
    
    print("🔄 Processing segments...")
    words = []
    segment_count = 0
    
    for segment in segments:
        segment_count += 1
        print(f"\n📝 Segment {segment_count}: [{segment.start:.2f}s - {segment.end:.2f}s]")
        print(f"   Text: {segment.text}")
        
        word_count_in_segment = 0
        for word in segment.words:
            words.append({
                "word": word.word,
                "start": word.start,
                "end": word.end
            })
            word_count_in_segment += 1
        
        print(f"   Words in segment: {word_count_in_segment}")
        print(f"   Total words so far: {len(words)}")
    
    print()
    print("=" * 60)
    print("✅ TRANSCRIPTION COMPLETE")
    print("=" * 60)
    print(f"📊 Total segments: {segment_count}")
    print(f"📊 Total words: {len(words)}")
    print(f"⏱️  End time: {time.strftime('%H:%M:%S')}")
    print(f"⏱️  Total processing time: {time.time() - start_time:.2f}s")
    print()
    
    # Print full transcript
    print("📜 FULL TRANSCRIPT:")
    print("-" * 40)
    full_text = " ".join(w["word"] for w in words)
    print(full_text)
    print("-" * 40)


test_func()