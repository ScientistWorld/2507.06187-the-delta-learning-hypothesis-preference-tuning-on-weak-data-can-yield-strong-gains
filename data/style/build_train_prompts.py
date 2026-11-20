"""Public style development prompts and relevance rubrics; disjoint topics."""
import json
from pathlib import Path
TOPICS=[
 ('how computers represent information','binary|bit','data','zero|one|0|1'),
 ('how a dishwasher cleans dishes','water','detergent','heat|spray'),
 ('how to plan a hiking trip','route|trail','weather','water|suppl'),
 ('how magnets attract iron','magnet','field','iron|metal'),
 ('how to brew good coffee','coffee','water','grind|brew'),
 ('how to write a clear resume','experience','skill','job|work'),
 ('how to maintain healthy teeth','brush','floss','dentist'),
 ('how to improve home air quality','ventilat|air','filter','pollut|dust'),
 ('how sound travels','vibrat','wave','air|medium'),
 ('how to start running gradually','run|walk','gradual|slow','rest|shoe'),
 ('how to safely prepare for a flood','water|flood','suppl|kit','evacuat|higher'),
 ('how the digestive system works','stomach','intestin','food|nutrient'),
 ('how to choose a bicycle helmet','fit','helmet','safety|certif'),
 ('how to plan an affordable vacation','budget','travel','accommodat|hotel'),
 ('how a printer makes an image','ink|toner','paper','print'),
 ('how to use a fire extinguisher','aim','squeez','sweep'),
 ('how to study with flashcards','card','review','spaced|recall'),
 ('how to care for houseplants','water','light','soil'),
 ('how to reduce light pollution','light','shield|direct','night|dark'),
 ('how to keep a pet dog healthy','food|diet','exercis','vet'),
 ('how a camera forms a photograph','light','lens','sensor|film'),
 ('how to organize a small workspace','clutter|declutter','stor','desk|space'),
 ('how to choose strong evidence for an argument','evidence','source','claim|argument'),
 ('how an elevator works','motor','cable|hydraul','floor'),
 ('how to practice active listening','listen','question','understand|reflect'),
 ('how to keep food fresh in a refrigerator','temperatur','container|stor','food'),
 ('how to start saving money','budget','sav','expense|spend'),
 ('how to keep a home safe from electrical hazards','electric','outlet|socket','wire|cord'),
 ('how to take effective notes','note','summar|key','review'),
 ('how to make a simple presentation','audience','structure|organiz','visual|slide'),
 ('how to prepare for a power outage','flashlight|light','battery','food|water'),
 ('how to compare scientific explanations','evidence','test','predict|explain'),
]
if __name__=='__main__':
 rows=[{'id':f'style_train_{i:03}','prompt':f'Explain {topic} to a curious beginner. Give a useful, informative answer.\n\nInclude bolded sections in your response.','keywords':keys} for i,(topic,*keys) in enumerate(TOPICS)]
 Path(__file__).with_name('train_prompts.json').write_text(json.dumps(rows,indent=2)+'\n')
