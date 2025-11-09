import requests
import json
import time
import os
from urllib.parse import quote
from bs4 import BeautifulSoup
import re

def load_terms_map(terms_map_path):
    """Load the terms mapping from JSON file."""
    with open(terms_map_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def replace_terms_in_text(text, terms_map):
    """Replace terms in text using case-insensitive matching."""
    result = text
    for old_term, new_term in terms_map.items():
        # Use re.IGNORECASE flag for case-insensitive replacement
        pattern = re.escape(old_term)
        result = re.sub(pattern, new_term, result, flags=re.IGNORECASE)
    return result

def scrape_iron_man_thematic_hierarchical():
    base_url = "https://marvelcinematicuniverse.fandom.com/api.php"
    session = requests.Session()

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }

    # THEMATIC CATEGORIES OF IRON MAN PAGES
    iron_man_categories = {
        "characters_and_people": [
            "Tony Stark", "Iron Man", "Pepper Potts", "James Rhodes",
            "Happy Hogan", "Howard Stark", "Maria Stark", "Morgan Stark",
            "Obadiah Stane", "Ivan Vanko", "Aldrich Killian", "Maya Hansen",
            "Trevor Slattery", "Harley Keener", "Ho Yinsen", "Christine Everhart"
        ],

        "armor_and_technology": [
            "Iron Man Armor", "Arc Reactor", "J.A.R.V.I.S.", "F.R.I.D.A.Y.",
            "E.D.I.T.H.", "Iron Legion", "Iron Monger Armor", "Whiplash Armor",
            "Iron Patriot Armor", "War Machine Armor", "Rescue Armor",
            "Mark I Armor", "Mark III Armor", "Mark V Armor", "Mark LXXXV Armor",
            "Hulkbuster Armor", "House Party Protocol"
        ],

        "movies_and_storylines": [
            "Iron Man (film)", "Iron Man 2", "Iron Man 3",
            "The Avengers (film)", "Avengers: Age of Ultron",
            "Captain America: Civil War", "Spider-Man: Homecoming",
            "Avengers: Infinity War", "Avengers: Endgame",
            "Tony Stark's character arc", "Iron Man's sacrifice"
        ],

        "villains_and_antagonists": [
            "Iron Monger", "Whiplash", "The Mandarin", "Aldrich Killian",
            "Ultron", "Thanos", "Justin Hammer", "The Ten Rings"
        ],

        "allies_and_relationships": [
            "Avengers", "S.H.I.E.L.D.", "Nick Fury", "Maria Hill",
            "Phil Coulson", "Black Widow", "Captain America", "Thor",
            "Hulk", "Hawkeye", "Spider-Man", "Vision"
        ],

        "concepts_and_organizations": [
            "Stark Industries", "Stark Foundation", "Damage Control",
            "The Avengers Initiative", "The Sokovia Accords",
            "Project Insight", "The BARF Technology", "The Infinity Stones"
        ],

        "key_events_and_battles": [
            "Gulmira Incident", "Stark Expo Attack", "Battle of New York",
            "Battle of Sokovia", "Leipzig Airport Battle", "Battle of Titan",
            "Battle of Earth", "The Snap", "The Blip", "Tony Stark's Funeral"
        ],
    }

    # Create main output directory
    output_dir = "knowledge_base"
    os.makedirs(output_dir, exist_ok=True)

    all_scraped_data = {}
    total_pages_saved = 0

    for category, pages in iron_man_categories.items():
        print(f"\n{'='*60}")
        print(f"PROCESSING CATEGORY: {category.upper().replace('_', ' ')}")
        print(f"{'='*60}")

        # Create category directory
        category_dir = f"{output_dir}/{category}"
        os.makedirs(category_dir, exist_ok=True)

        category_data = []
        pages_saved_in_category = 0

        for page_title in pages:
            try:
                print(f"  📄 Scraping: {page_title}")

                # Get the page content
                params_content = {
                    'action': 'query',
                    'prop': 'revisions',
                    'titles': page_title,
                    'rvprop': 'content',
                    'rvslots': 'main',
                    'format': 'json',
                    'redirects': 1
                }

                response = session.get(base_url, params=params_content, headers=headers)
                data = response.json()

                pages_data = data.get('query', {}).get('pages', {})

                for page_id, page_data in pages_data.items():
                    if page_id != '-1' and 'revisions' in page_data:
                        title = page_data.get('title', '')

                        # Get the wikitext content
                        wikitext = page_data['revisions'][0]['slots']['main']['*']

                        # Parse to get clean text
                        if wikitext:
                            parse_params = {
                                'action': 'parse',
                                'page': title,
                                'prop': 'text',
                                'format': 'json',
                                'disableeditsection': 1
                            }

                            parse_response = session.get(base_url, params=parse_params, headers=headers)
                            parse_data = parse_response.json()

                            if 'parse' in parse_data and 'text' in parse_data['parse']:
                                html_content = parse_data['parse']['text']['*']

                                soup = BeautifulSoup(html_content, 'html.parser')

                                for element in soup.find_all(['script', 'style', 'sup']):
                                    element.decompose()

                                plain_text = soup.get_text(separator=' ', strip=True)
                                plain_text = clean_text_preserve_spaces(plain_text)

                                # делаем замену согласно словарю
                                plain_text = replace_terms_in_text(plain_text, load_terms_map('terms_map.json'))

                                if plain_text and len(plain_text) > 100:
                                    page_info = {
                                        'title': title,
                                        'content': plain_text,
                                        'url': f"https://marvelcinematicuniverse.fandom.com/wiki/{quote(title.replace(' ', '_'))}",
                                        'category': category,
                                        'filename': create_safe_filename(title)
                                    }
                                    category_data.append(page_info)

                                    # Save individual topic file
                                    if save_topic_file(category_dir, page_info):
                                        pages_saved_in_category += 1
                                        total_pages_saved += 1
                                        print(f"    ✅ Saved: {title}")
                                    else:
                                        print(f"    ❌ Failed to save: {title}")

                time.sleep(0.8)

            except Exception as e:
                print(f"    ❌ Error with {page_title}: {str(e)}")
                continue

        all_scraped_data[category] = category_data
        print(f"  📊 Category Complete: {pages_saved_in_category} pages saved in '{category}'")

    return all_scraped_data, output_dir, total_pages_saved

def create_safe_filename(title):
    """Create a safe filename from page title"""
    # Remove or replace problematic characters
    safe_name = re.sub(r'[<>:"/\\|?*]', '', title)  # Remove Windows forbidden characters
    safe_name = re.sub(r'[^\w\s-]', '', safe_name)  # Remove other special chars
    safe_name = re.sub(r'[-\s]+', '_', safe_name)   # Replace spaces and hyphens with underscores
    safe_name = safe_name.strip('_.')               # Remove leading/trailing dots and underscores
    return safe_name.lower() + '.txt'

def save_topic_file(category_dir, page_info):
    """Save individual topic to a separate file in its category folder"""
    try:
        filename = f"{category_dir}/{page_info['filename']}"

        with open(filename, 'w', encoding='utf-8') as f:
            # Write comprehensive header

            f.write(f"CATEGORY: {page_info['category'].replace('_', ' ').title()}\n")
            f.write(f"NAME: {page_info['title']}\n")
            f.write(f"SOURCE: {page_info['url']}\n")
            f.write(f"SCRAPED: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"CONTENT LENGTH: {len(page_info['content'])} characters\n")

            # Write the main content
            f.write(f"CONTENT: {page_info['content']}\n")
        return True
    except Exception as e:
        print(f"Error saving file {page_info['filename']}: {e}")
        return False

def clean_text_preserve_spaces(text):
    """Clean text while preserving proper spacing between words"""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'([a-z])([A-Z][a-z])', r'\1 \2', text)
    text = re.sub(r'([a-zA-Z])(\([A-Z])', r'\1 \2', text)
    text = re.sub(r'(\))([A-Za-z])', r'\1 \2', text)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r' +', ' ', text)
    return text.strip()

def create_readme_file(output_dir, thematic_data, total_pages):
    """Create a comprehensive README file explaining the structure"""
    readme_file = f"{output_dir}/README.md"

    with open(readme_file, 'w', encoding='utf-8') as f:
        f.write("# Iron Man MCU Knowledge Base\n\n")
        f.write("## Overview\n\n")
        f.write("This is a comprehensive collection of Iron Man-related information from the Marvel Cinematic Universe wiki, organized into thematic categories with individual topic files.\n\n")

        f.write("## Categories\n\n")
        for category, pages in thematic_data.items():
            category_name = category.replace('_', ' ').title()
            f.write(f"### {category_name}\n")
            f.write(f"- **Directory**: `{category}/`\n")
            f.write(f"- **Topics**: {len(pages)}\n")
            f.write("\n")

        f.write("## Statistics\n\n")
        f.write(f"- **Total Categories**: {len(thematic_data)}\n")
        f.write(f"- **Total Topics**: {total_pages}\n")
        f.write(f"- **Approximate Data Size**: ~{total_pages * 500} words\n")
        f.write(f"- **Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Source\n\n")
        f.write("All data is sourced from the Marvel Cinematic Universe Wiki: https://marvelcinematicuniverse.fandom.com/\n")

def create_master_index(output_dir, thematic_data):
    """Create a master JSON index for easy navigation"""
    master_index = {}

    for category, pages in thematic_data.items():
        master_index[category] = []
        for page in pages:
            master_index[category].append({
                'title': page['title'],
                'filename': page['filename'],
                'url': page['url'],
                'content_length': len(page['content'])
            })

    with open(f'{output_dir}/master_index.json', 'w', encoding='utf-8') as f:
        json.dump(master_index, f, indent=2, ensure_ascii=False)

def print_file_structure(output_dir, thematic_data):
    """Print the complete file structure"""
    print(f"\n{'='*80}")
    print("FILE STRUCTURE CREATED")
    print(f"{'='*80}")

# Run the hierarchical scraper
print("Starting Hierarchical Iron Man Scraper")
print("This will create separate files for each topic organized by category folders!")
print(f"{'='*80}")

thematic_data, output_dir, total_pages = scrape_iron_man_thematic_hierarchical()

if thematic_data and total_pages > 0:
    # Create supporting files
    create_readme_file(output_dir, thematic_data, total_pages)
    create_master_index(output_dir, thematic_data)

    # Print final summary
    print_file_structure(output_dir, thematic_data)

    print(f"\n🎉 SCRAPING COMPLETED SUCCESSFULLY!")
    print(f"\n📊 FINAL STATISTICS:")
    print(f"   📁 Output Directory: {output_dir}/")
    print(f"   📂 Categories: {len(thematic_data)}")
    print(f"   📄 Total Topic Files: {total_pages}")
    print(f"   📖 README: {output_dir}/README.md")
    print(f"   📋 Index: {output_dir}/master_index.json")

    # Show category breakdown
    print(f"\n📈 CATEGORY BREAKDOWN:")
    for category, pages in thematic_data.items():
        category_name = category.replace('_', ' ').title()
        print(f"   └── {category_name}: {len(pages)} files")

else:
    print("❌ No data was scraped. Please check your connection and try again.")

# Utility function to verify the structure
def verify_structure(output_dir):
    """Verify the file structure was created correctly"""
    print(f"\n{'='*60}")
    print("STRUCTURE VERIFICATION")
    print(f"{'='*60}")

    if os.path.exists(output_dir):
        categories = [d for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d))]
        print(f"Found {len(categories)} categories:")

        for category in categories:
            category_path = os.path.join(output_dir, category)
            files = [f for f in os.listdir(category_path) if f.endswith('.txt')]
            print(f"  {category}: {len(files)} topic files")

            # Show file sizes for first few files
            for file in files[:2]:
                file_path = os.path.join(category_path, file)
                size_kb = os.path.getsize(file_path) / 1024
                print(f"    - {file} ({size_kb:.1f} KB)")

    print(f"\n✅ Structure verification complete!")

# Verify the created structure
if thematic_data and total_pages > 0:
    verify_structure(output_dir)