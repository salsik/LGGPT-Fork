# -*- coding:utf-8 -*-

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='rico', choices=['publaynet', 'rico','rico_pr', 'magazine', 'slide'])
parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to validate')
opt = parser.parse_args()

data_config = {
    'publaynet': './data/publaynet/val_prompt.txt',
    'rico': './data/rico/test.txt',
    'rico_pr': './data/rico/test_prompt.txt',
    'magazine': './data/magazine/test_prompt.txt',
    'slide': './data/slide/test_prompt.txt',
}

def validate_data(data_path, num_samples=10):
    print(f"\n{'='*80}")
    print(f"Validating data from: {data_path}")
    print(f"{'='*80}\n")
    
    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        print(f"✓ Total lines in file: {len(lines)}")
        
        if len(lines) == 0:
            print("✗ ERROR: File is empty!")
            return False
        
        # Validate samples
        valid_count = 0
        invalid_indices = []
        
        for i in range(min(num_samples, len(lines))):
            line = lines[i].strip()
            parts = line.split(' ', 1)  # ← FIXED: Split only on first space
            
            print(f"\n--- Sample {i} ---")
            print(f"Raw line: {line[:100]}...")  # Print first 100 chars
            print(f"Number of parts after split: {len(parts)}")
            
            if len(parts) != 2:
                print(f"✗ ERROR: Line should have exactly 2 parts (name and label)")
                invalid_indices.append(i)
                continue
            
            name = parts[0]
            label_str = parts[1]
            
            print(f"Name: {name}")
            print(f"Label string: {label_str[:50]}...")  # First 50 chars of label
            
            # Parse label
            label_list = label_str.split(';')
            print(f"Number of semicolon-separated elements: {len(label_list)}")
            
            if len(label_list) < 4:
                print(f"✗ ERROR: Label has fewer than 4 elements (need at least: elements, W,H, columns, type)")
                invalid_indices.append(i)
                continue
            
            # Check last 3 elements
            try:
                layout_type = label_list[-1]
                column = label_list[-2]
                wh_str = label_list[-3]
                
                print(f"Layout type: {layout_type}")
                print(f"Columns: {column}")
                print(f"W,H string: {wh_str}")
                
                # Parse W,H
                W, H = [float(x) for x in wh_str.split(',')]
                print(f"Width: {W}, Height: {H}")
                
                # Check elements
                num_elements = label_list[0]
                print(f"Number of elements: {num_elements}")
                print(f"Element samples: {label_list[1:min(4, len(label_list))]}")  # First 3 elements
                
                print(f"✓ Sample {i} is VALID")
                valid_count += 1
                
            except Exception as e:
                print(f"✗ ERROR parsing sample {i}: {str(e)}")
                invalid_indices.append(i)
        
        print(f"\n{'='*80}")
        print(f"SUMMARY:")
        print(f"  Valid samples: {valid_count}/{num_samples}")
        print(f"  Invalid samples: {len(invalid_indices)}")
        if invalid_indices:
            print(f"  Invalid indices: {invalid_indices}")
        print(f"{'='*80}\n")
        
        return len(invalid_indices) == 0
        
    except FileNotFoundError:
        print(f"✗ ERROR: File not found: {data_path}")
        return False
    except Exception as e:
        print(f"✗ ERROR reading file: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
if __name__ == '__main__':
    data_path = data_config[opt.dataset]
    is_valid = validate_data(data_path, opt.num_samples)
    
    if is_valid:
        print("✓ All samples are valid!")
        sys.exit(0)
    else:
        print("✗ Some samples are invalid. Please check the errors above.")
        sys.exit(1)