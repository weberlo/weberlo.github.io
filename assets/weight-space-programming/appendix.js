const appendix = document.querySelector('.post-appendix');
const appendixLink = document.querySelector('#markdown-toc > li > a[href="#appendix"]');
const appendixList = appendixLink?.nextElementSibling;

if (appendixLink && appendixList) {
  const item = appendixLink.parentElement;
  const disclosure = document.createElement('details');
  const summary = document.createElement('summary');
  summary.textContent = appendixLink.textContent;
  disclosure.append(summary, appendixList);
  appendixLink.replaceWith(disclosure);
  item.classList.add('appendix-toc-item');
}

function openAppendix(target) {
  if (!target || !appendix.contains(target) || target.closest('summary') || appendix.open) {
    return false;
  }
  appendix.open = true;
  return true;
}

function revealAppendixTarget() {
  const target = document.querySelector(':target');
  if (openAppendix(target)) {
    target.scrollIntoView();
  }
}

appendix.closest('.entry').addEventListener('click', event => {
  const link = event.target.closest('a[href^="#"]');
  if (link && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) {
    openAppendix(document.getElementById(link.hash.slice(1)));
  }
});
window.addEventListener('hashchange', revealAppendixTarget);
revealAppendixTarget();
