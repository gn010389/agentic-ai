import re

with open('.venv/Lib/site-packages/chainlit/frontend/dist/assets/index-LFVFt-Wr.js', 'r', encoding='utf-8') as f:
    content = f.read()

# Search for streaming-related step label logic
for pattern in ['streaming', 'defaultOpen', 'step_name', 'stepName', 'step.name', 'tool_call']:
    positions = [m.start() for m in re.finditer(re.escape(pattern), content)]
    print(f'Pattern "{pattern}": {len(positions)} occurrences')

print()

# The "Used"/"Using" text is likely in i18n translation or a const
# Search translation files
import os
trans_dir = '.venv/Lib/site-packages/chainlit/translations'
if os.path.exists(trans_dir):
    for fname in os.listdir(trans_dir):
        fpath = os.path.join(trans_dir, fname)
        with open(fpath, 'r', encoding='utf-8') as f:
            text = f.read()
        if 'Used' in text or 'Using' in text:
            print(f'\nFound in translation file: {fname}')
            for line in text.split('\n'):
                if 'Used' in line or 'Using' in line:
                    print(line)
