import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time
import os
import argparse
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskID, TimeElapsedColumn
from rich.text import Text
from rich.prompt import Prompt, Confirm
from rich.panel import Panel
from rich.table import Table
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

def normalize_url(url):
    """Normalize URL by removing fragment (#anchor)"""
    parsed = urlparse(url)
    return parsed._replace(fragment='').geturl()

def get_text_from_page(url):
    """
    Fetches the page content and extracts clean text optimized for LLM consumption.
    """
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')

        # Remove scripts, styles, and other non-content elements
        for element in soup(["script", "style", "nav", "footer", "aside", "header",
                           "form", "button", "input", "select", "textarea",
                           "iframe", "embed", "object", "video", "audio",
                           "canvas", "svg", "img", "figure", "figcaption"]):
            element.decompose()

        # Remove common ad/sidebar elements by class/id
        for selector in ['.ad', '.ads', '.advertisement', '.sidebar', '.menu',
                        '.navigation', '.breadcrumb', '.pagination', '.social-share',
                        '.comments', '.related-posts', '#sidebar', '#menu', '#nav']:
            for element in soup.select(selector):
                element.decompose()

        # Extract text from main content areas (common classes/ids for docs)
        main_content = (soup.find('main') or
                       soup.find('article') or
                       soup.find(class_=lambda c: c and ('content' in c.lower() or 'main' in c.lower())) or
                       soup.find(id=lambda i: i and ('content' in i.lower() or 'main' in i.lower())) or
                       soup)

        # Get page title
        title = soup.find('title')
        page_title = title.get_text().strip() if title else "Untitled Page"

        # Extract headings for structure
        headings = []
        for h in main_content.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
            level = int(h.name[1])
            text = h.get_text().strip()
            if text:
                headings.append({'level': level, 'text': text})

        # Extract main text content
        text = main_content.get_text(separator='\n', strip=True)

        # Clean up the text: remove extra whitespace and short lines
        lines = []
        for line in text.splitlines():
            line = line.strip()
            if line and len(line) > 10:  # Skip very short lines (likely navigation/etc)
                lines.append(line)

        clean_text = '\n'.join(lines)

        # Extract a summary (first paragraph or first 200 chars)
        summary = ""
        if clean_text:
            first_para = clean_text.split('\n\n')[0] if '\n\n' in clean_text else clean_text[:200]
            summary = first_para.replace('\n', ' ').strip()
            if len(summary) > 150:
                summary = summary[:147] + "..."

        return {
            'title': page_title,
            'summary': summary,
            'headings': headings,
            'content': clean_text
        }
    except Exception as e:
        return f"Error fetching {url}: {e}"

def extract_links_from_page(url):
    """
    Extracts all internal links from a page.
    Returns a list of normalized URLs.
    """
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        links = []
        domain = urlparse(url).netloc

        for link in soup.find_all('a', href=True):
            href = link['href']
            full_url = urljoin(url, href)
            full_url = normalize_url(full_url)
            parsed = urlparse(full_url)
            # Only include internal links
            if parsed.netloc == domain:
                links.append(full_url)

        return links
    except Exception as e:
        return []

def crawl_site(start_url, domain, follow_links=True, max_links=100, progress=None, task_id=None, console=None):
    """
    Crawls the site starting from start_url, staying within the domain.
    Uses concurrent processing for link discovery and content fetching.
    """
    visited = set()
    to_visit = [normalize_url(start_url)]
    content = {}
    links_found = 0

    # Thread-safe data structures
    content_lock = threading.Lock()
    visited_lock = threading.Lock()
    to_visit_lock = threading.Lock()

    def fetch_content(url):
        """Fetch content from a single URL"""
        try:
            data = get_text_from_page(url)
            with content_lock:
                if not isinstance(data, str) or not data.startswith("Error"):
                    content[url] = data
            if console:
                console.print(f"[green]✓[/green] Fetched content from {url}")
            return url, data
        except Exception as e:
            if console:
                console.print(f"[red]✗[/red] Failed to fetch {url}: {e}")
            return url, None

    def discover_links(url):
        """Discover links from a single URL"""
        try:
            links = extract_links_from_page(url)
            new_links = []
            with visited_lock, to_visit_lock:
                for link in links:
                    if (link not in visited and
                        link not in to_visit and
                        len(to_visit) + len(new_links) < max_links):
                        new_links.append(link)
                to_visit.extend(new_links)
            if console and new_links:
                console.print(f"[blue]🔗[/blue] Found {len(new_links)} new links from {url}")
            return new_links
        except Exception as e:
            if console:
                console.print(f"[red]✗[/red] Failed to discover links from {url}: {e}")
            return []

    with ThreadPoolExecutor(max_workers=5) as content_executor, \
         ThreadPoolExecutor(max_workers=3) as link_executor:

        content_futures = []
        link_futures = []

        while to_visit and links_found < max_links:
            # Get current batch to process
            with to_visit_lock:
                current_batch = to_visit[:5]  # Process 5 at a time
                to_visit = to_visit[5:]

            for url in current_batch:
                with visited_lock:
                    if url in visited:
                        continue
                    visited.add(url)
                links_found += 1

                if progress:
                    progress.update(task_id, description=f"Processing {url} (links {links_found}/{max_links})")

                # Submit content fetching task
                content_futures.append(content_executor.submit(fetch_content, url))

                # Submit link discovery task if following links
                if follow_links:
                    link_futures.append(link_executor.submit(discover_links, url))

            # Wait for current batch to complete
            for future in as_completed(content_futures + link_futures):
                future.result()

            content_futures.clear()
            link_futures.clear()

            time.sleep(0.5)  # Be polite to the server

    return content

def categorize_pages(content, base_url):
    """
    Categorize pages based on their URL structure for better organization.
    """
    categories = {}

    for url, data in content.items():
        if isinstance(data, str) and data.startswith("Error"):
            continue

        # Remove base URL and get path
        path = url.replace(base_url, '').lstrip('/')

        # Categorize based on path structure
        if not path or path == '':
            category = 'Home'
        elif path.startswith('getting-started'):
            category = 'Getting Started'
        elif path.startswith('guides'):
            category = 'Guides'
        elif path.startswith('reference'):
            category = 'Reference'
        elif path.startswith('components'):
            category = 'Components'
        elif path.startswith('resources'):
            category = 'Resources'
        else:
            # Try to infer from path segments
            segments = path.split('/')
            if len(segments) > 1:
                category = segments[0].replace('-', ' ').title()
            else:
                category = 'Documentation'

        if category not in categories:
            categories[category] = []

        # Extract title and summary
        if isinstance(data, dict):
            title = data.get('title', path.replace('-', ' ').title())
            summary = data.get('summary', '')
        else:
            title = path.replace('-', ' ').title()
            summary = data[:150] + '...' if len(data) > 150 else data

        categories[category].append({
            'url': url,
            'title': title,
            'summary': summary,
            'path': path
        })

    return categories

def generate_llm_txt(content, output_file="llm.txt", print_to_console=False, base_url="https://starlight.astro.build"):
    """
    Generates the llm.txt file from crawled content following the llm.txt standard.
    If print_to_console is True, prints to console instead of saving.
    """
    from datetime import datetime

    # Filter out error entries
    valid_content = {url: data for url, data in content.items()
                    if not (isinstance(data, str) and data.startswith("Error"))}

    if not valid_content:
        output = "# No Content Available\n\n> Error: No valid content was crawled.\n"
    else:
        # Title and description
        output = "# Starlight Documentation\n\n"
        output += "> Comprehensive documentation for Starlight, a documentation framework built on Astro. This file contains crawled content optimized for LLM consumption.\n\n"

        # Metadata
        crawl_date = datetime.now().strftime("%Y-%m-%d %H:%M UTC")
        output += f"Last crawled: {crawl_date}\n"
        output += f"Pages crawled: {len(valid_content)}\n"
        output += f"Source: {base_url}\n\n"

        # Categorize pages
        categories = categorize_pages(valid_content, base_url)

        # Generate sections
        for category, pages in categories.items():
            output += f"## {category}\n\n"

            for page in pages:
                # Create link with description
                link_text = f"[{page['title']}]({page['url']})"
                if page['summary']:
                    link_text += f": {page['summary']}"
                output += f"- {link_text}\n"

            output += "\n"

    if print_to_console:
        console = Console()
        console.print(output)
    else:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(output)

def interactive_main():
    console = Console()
    console.print(Panel.fit("[bold blue]🚀 Starlight Documentation Crawler[/bold blue]\n[dim]Crawl documentation sites and generate llm.txt files[/dim]"))

    # Get parameters with defaults
    follow_links = True  # Default to True
    max_links = 100  # Default max links
    output_file = "llm.txt"  # Default output file
    print_to_console = False  # Default to save to file

    # Get URL
    start_url = "https://starlight.astro.build/getting-started/"  # Default URL
    domain = urlparse(start_url).netloc

    # Create a table for current status
    status_table = Table(title="Crawling Status")
    status_table.add_column("Metric", style="cyan")
    status_table.add_column("Value", style="magenta")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        crawl_task = progress.add_task("Starting crawl...", total=None)

        content = crawl_site(start_url, domain, follow_links, max_links, progress, crawl_task, console)

        progress.update(crawl_task, description=f"Completed! Crawled {len(content)} pages.")

        # Update status table
        status_table.add_row("Pages crawled", str(len(content)))
        status_table.add_row("Links processed", str(max_links))
        status_table.add_row("Domain", domain)
        console.print(status_table)

        if print_to_console:
            console.print(f"\n[bold green]📄 Generating output to console...[/bold green]")
            generate_llm_txt(content, print_to_console=True)
        else:
            console.print(f"\n[bold green]💾 Generating {output_file}...[/bold green]")
            generate_llm_txt(content, output_file)
            console.print(f"[bold green]✅ {output_file} generated successfully![/bold green]")

def main():
    parser = argparse.ArgumentParser(description="Crawl documentation sites and generate llm.txt")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive mode")
    parser.add_argument("--url", type=str, default="https://starlight.astro.build/getting-started/", help="Starting URL")
    parser.add_argument("--follow-links", action="store_true", default=True, help="Follow internal links")
    parser.add_argument("--no-follow-links", action="store_false", dest="follow_links", help="Don't follow internal links")
    parser.add_argument("--max-links", type=int, default=100, help="Maximum number of links to follow (default: 100)")
    parser.add_argument("--output", type=str, default="llm.txt", help="Output file name (default: llm.txt)")
    parser.add_argument("--print", action="store_true", help="Print to console instead of saving to file")
    args = parser.parse_args()

    if args.interactive:
        interactive_main()
    else:
        console = Console()
        domain = urlparse(args.url).netloc

        # Create a table for current status
        status_table = Table(title="Crawling Status")
        status_table.add_column("Metric", style="cyan")
        status_table.add_column("Value", style="magenta")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            crawl_task = progress.add_task("Starting crawl...", total=None)

            content = crawl_site(args.url, domain, args.follow_links, args.max_links, progress, crawl_task, console)

            progress.update(crawl_task, description=f"Completed! Crawled {len(content)} pages.")

            # Update status table
            status_table.add_row("Pages crawled", str(len(content)))
            status_table.add_row("Links processed", str(args.max_links))
            status_table.add_row("Domain", domain)
            status_table.add_row("Start URL", args.url)
            console.print(status_table)

            if args.print:
                console.print(f"\n[bold green]📄 Generating output to console...[/bold green]")
                generate_llm_txt(content, print_to_console=True)
            else:
                console.print(f"\n[bold green]💾 Generating {args.output}...[/bold green]")
                generate_llm_txt(content, args.output)
                console.print(f"[bold green]✅ {args.output} generated successfully![/bold green]")

if __name__ == "__main__":
    main()